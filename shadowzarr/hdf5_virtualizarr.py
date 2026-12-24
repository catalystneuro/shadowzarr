"""Generate a reference file system from an HDF5 file parsed by VirtualiZarr.

This is what generate_rfs(..., parser="virtualizarr") runs. VirtualiZarr's
HDFParser walks the file and gives the metadata of every node and the byte
range of every chunk. What is left to do here is to store that the way
shadowzarr and hdmf-zarr do:

- Links and object references, which HDFParser writes with relative paths
  following the Links and Object References convention
  (https://github.com/hdmf-dev/zarr-links-references), are translated to the
  attributes hdmf-zarr reads: _LINKS, _REFERENCE, _REFERENCE_FIELDS, and _DTYPE.
- Small arrays and all strings are stored inline, each in one chunk.
- A large contiguous dataset is split into slabs.

Attributes that are NaN or infinite are encoded by RfsBuilder.build.

Requires virtualizarr (pip install shadowzarr[virtualizarr]).
"""

from __future__ import annotations

import json
import os
import posixpath
from typing import Any
from urllib.parse import urlsplit

import numpy as np

from .builder import DEFAULT_CODECS, RfsBuilder, chunk_key, contiguous_chunk_shape
from .hdf5 import (
    STRING_CODECS,
    _add_dtype_attrs,
    _compound_dtype_to_zarr_v3,
    _encode_compound_fill_value,
    _encode_vlen_utf8,
    _inline_chunk,
    _one_chunk,
)
from .virtualizarr import _INLINED, _add_manifest, _array_metadata_json, _metadata_json

# Arrays with fewer values than this are stored inline
_INLINE_SIZE = 1000
_LINKS_CONVENTIONS = {"links_references", "ref"}


def generate(
    url: str,
    *,
    local_path: str | None,
    chunk_index_threshold: int | None,
    contiguous_chunk_bytes: int | None,
    record_sources: bool,
) -> dict:
    """The reference file system of the HDF5 file at url, read from local_path if that is given."""
    reader = _open(local_path or url)
    try:
        group = _parse(url, reader)._group
        walk = _Walk(url, reader, chunk_index_threshold, contiguous_chunk_bytes)
        walk.group(group, "")
        walk.read_small_arrays()
    finally:
        reader.close()
    _add_dtype_attrs(walk.builder.refs)
    return walk.builder.build(record_sources=record_sources)


def _open(path_or_url: str) -> Any:
    if path_or_url.startswith(("http://", "https://")):
        from .remfile import ShadowZarrRemfile

        return ShadowZarrRemfile(path_or_url)
    return open(path_or_url, "rb")


def _parse(url: str, reader: Any) -> Any:
    """The ManifestStore of the HDF5 file at url, read through reader."""
    from obspec_utils.registry import ObjectStoreRegistry
    from obstore.store import MemoryStore
    from virtualizarr.parsers import HDFParser

    if "://" not in url:
        url = "file://" + os.path.abspath(url)
    parts = urlsplit(url)
    # HDFParser looks the store up, but everything is read through reader
    registry = ObjectStoreRegistry({f"{parts.scheme}://{parts.netloc}": MemoryStore()})
    parser = HDFParser(links_and_references=True, reader_factory=lambda store, path: reader)
    return parser(url=url, registry=registry)


class _Walk:
    """Adds the nodes of a parsed file to a builder."""

    def __init__(
        self, url: str, reader: Any, chunk_index_threshold: int | None, contiguous_chunk_bytes: int | None
    ) -> None:
        self.builder = RfsBuilder()
        self._url = url
        self._reader = reader
        self._chunk_index_threshold = chunk_index_threshold
        self._contiguous_chunk_bytes = contiguous_chunk_bytes
        reader.seek(0, os.SEEK_END)
        self._file_size = reader.tell()
        self._spec_location: str | None = None
        self._small: list[tuple[str, Any, dict]] = []

    def group(self, group: Any, path: str) -> None:
        stored = json.loads(_metadata_json(group.metadata)).get("attributes", {})
        attrs = _translate_attrs(stored, path)
        if not path and isinstance(attrs.get(".specloc"), dict):
            # hdmf-zarr stores the root .specloc as a plain path, not a reference
            self._spec_location = attrs[".specloc"]["_REFERENCE"]["path"].strip("/")
            attrs[".specloc"] = self._spec_location
        links = _links(stored, path)
        if links:
            attrs["_LINKS"] = links
        self.builder.add_group(path, attrs)
        for name, array in group.arrays.items():
            self._array(array, f"{path}/{name}" if path else name)
        for name, subgroup in group.groups.items():
            self.group(subgroup, f"{path}/{name}" if path else name)

    def _array(self, array: Any, path: str) -> None:
        meta = json.loads(_array_metadata_json(array.metadata))
        _drop_phony_dimension_names(meta)
        size = int(np.prod(meta["shape"]))
        if _holds_text(meta) or _references(meta) or size < _INLINE_SIZE:
            self._small.append((path, array, meta))
            return
        meta["attributes"] = _translate_attrs(meta.get("attributes", {}), path)
        if self._add_slabs(array, path, meta):
            return
        self.builder.set_metadata(path, meta)
        threshold = self._chunk_index_threshold
        if threshold is not None:
            # Counting the chunks that were never written, any number of the others is indexed
            threshold = 0 if array.manifest._paths.size > threshold else None
        _add_manifest(self.builder, path, array, threshold, lambda coords: coords, lambda _: self._url)

    def _add_slabs(self, array: Any, path: str, meta: dict) -> bool:
        """Split an uncompressed array stored in one piece into slabs; return whether that was done."""
        shape = meta["shape"]
        grid = meta["chunk_grid"]["configuration"]
        manifest = array.manifest
        if [c["name"] for c in meta["codecs"]] != ["bytes"] or grid["chunk_shape"] != shape:
            return False
        if manifest._paths.size != 1 or manifest._paths.item() in ("", _INLINED):
            return False
        itemsize = array.dtype.itemsize
        slab = contiguous_chunk_shape(shape, itemsize, self._contiguous_chunk_bytes)
        if slab == shape:
            return False
        grid["chunk_shape"] = slab
        self.builder.set_metadata(path, meta)
        self.builder.add_contiguous_chunks(
            path, url=self._url, start=int(manifest._offsets.item()), shape=shape, chunk_shape=slab,
            itemsize=itemsize, file_size=self._file_size,
        )
        return True

    # -- Arrays stored inline --

    def read_small_arrays(self) -> None:
        """Add the small arrays, whose values are read here in the order the file stores them."""
        wanted = []
        for path, array, _ in self._small:
            manifest = array.manifest
            for coords in np.argwhere((manifest._paths != "") & (manifest._paths != _INLINED)):
                at = tuple(int(c) for c in coords)
                wanted.append((int(manifest._offsets[at]), int(manifest._lengths[at]), path, at))
        chunks: dict[str, dict] = {path: dict(_inlined(array)) for path, array, _ in self._small}
        for offset, length, path, at in sorted(wanted):
            self._reader.seek(offset)
            chunks[path][at] = self._reader.read(length)
        for path, array, meta in self._small:
            self._add_inline(path, array, meta, chunks[path])

    def _add_inline(self, path: str, array: Any, meta: dict, chunks: dict) -> None:
        shape = meta["shape"]
        attrs = _translate_attrs(meta.get("attributes", {}), path)
        references = _references(meta)
        dimension_names = meta.get("dimension_names")
        if _holds_text(meta):
            if references:
                attrs["_DTYPE"] = "object_reference"
            # hdmf-zarr reads a cached specification as a scalar string. Files
            # written by HDMF before 2.0 hold it in an array of one.
            if shape == [1] and self._spec_location and path.startswith(self._spec_location + "/"):
                shape, dimension_names = [], None
            strings = [_text(value) for value in _values(meta, chunks).reshape(-1).tolist()]
            if references:
                strings = [_absolute(path, s) if s else "" for s in strings]
            data = _encode_vlen_utf8(strings)
            data_type, fill_value, codecs, empty = "string", "", STRING_CODECS, not strings
        else:
            data_type, fill_value, codecs = meta["data_type"], meta["fill_value"], DEFAULT_CODECS
            data = _only_chunk(meta, chunks)
            if data is None or references:
                values = _values(meta, chunks)
                if references:
                    attrs["_REFERENCE_FIELDS"] = references
                    values = _absolute_fields(values, references, path)
                    data_type = _compound_dtype_to_zarr_v3(values.dtype)
                    fill_value = _encode_compound_fill_value(values.dtype)
                data = values.astype(values.dtype.newbyteorder("<")).tobytes()
            empty = not data
        codecs, stored = _inline_chunk(codecs, data)
        self.builder.add_array(
            path, shape=shape, data_type=data_type, chunk_shape=_one_chunk(shape), codecs=codecs,
            fill_value=fill_value, attributes=attrs, dimension_names=dimension_names,
        )
        if not empty:
            self.builder.add_inline_chunk(path, [0] * len(shape), stored)


def _drop_phony_dimension_names(meta: dict) -> None:
    """Leave out the names HDFParser makes up for dimensions that have no scale in the file."""
    names = [None if n is None or n.startswith("phony_dim_") else n for n in meta.pop("dimension_names", None) or []]
    if any(names):
        meta["dimension_names"] = names


def _inlined(array: Any) -> dict:
    return getattr(array.manifest, "_inlined", {})


def _only_chunk(meta: dict, chunks: dict) -> bytes | None:
    """The stored bytes of an array that is one uncompressed little-endian chunk, or None if it is not."""
    if len(chunks) != 1 or meta["chunk_grid"]["configuration"]["chunk_shape"] != meta["shape"]:
        return None
    codecs = meta["codecs"]
    if [c["name"] for c in codecs] != ["bytes"] or codecs[0].get("configuration", {}).get("endian") == "big":
        return None
    return bytes(next(iter(chunks.values())))


def _values(meta: dict, chunks: dict) -> np.ndarray:
    """The values of an array whose stored chunks are in memory, decoded by zarr."""
    import zarr
    from zarr.core.buffer import default_buffer_prototype
    from zarr.storage import MemoryStore

    buffer = default_buffer_prototype().buffer
    contents = {"zarr.json": buffer.from_bytes(json.dumps({**meta, "attributes": {}}).encode())}
    for coords, data in chunks.items():
        contents[chunk_key("", coords)] = buffer.from_bytes(bytes(data))
    return np.asarray(zarr.open_array(MemoryStore(contents), mode="r", zarr_format=3)[...])


# -- Text and references --


def _holds_text(meta: dict) -> bool:
    data_type = meta["data_type"]
    name = data_type["name"] if isinstance(data_type, dict) else data_type
    return name in ("string", "null_terminated_bytes", "fixed_length_utf32")


def _text(value: Any) -> str:
    return value.decode("utf-8") if isinstance(value, bytes) else str(value)


def _references(meta: dict) -> bool | list[str]:
    """True if the values of an array are references, or the names of the fields that are."""
    return meta.get("attributes", {}).get("links_references", {}).get("references", False)


def _absolute(holder: str, node: str) -> str:
    """The absolute path of node, which is relative to the node at holder."""
    return posixpath.normpath(posixpath.join("/", holder, node))


def _absolute_fields(values: np.ndarray, fields: list[str], path: str) -> np.ndarray:
    """A compound array with the paths in its reference fields made absolute."""
    paths = {f: [_absolute(path, p) if p else "" for p in values[f].reshape(-1).tolist()] for f in fields}
    dtype = np.dtype([
        (n, f"<U{max([len(p) for p in paths[n]] + [1])}" if n in paths else values.dtype[n]) for n in values.dtype.names
    ])
    out = np.zeros(values.shape, dtype=dtype)
    for name in dtype.names:
        out[name] = np.reshape(paths[name], values.shape) if name in paths else values[name]
    return out


def _reference(ref: dict, path: str) -> dict:
    """The source and absolute path that a ref object of the node at path stands for."""
    if "uri" in ref:
        return {"source": ref["uri"], "path": ref["node"]}
    return {"source": ".", "path": _absolute(path, ref["node"])}


def _translate_value(value: Any, path: str) -> Any:
    if isinstance(value, dict) and set(value) == {"ref"}:
        return {"_REFERENCE": _reference(value["ref"], path)}
    if isinstance(value, list):
        return [_translate_value(item, path) for item in value]
    return value


def _translate_attrs(attributes: dict, path: str) -> dict:
    """The attributes of the node at path, with references as hdmf-zarr writes them.

    What registers and describes the links convention is left out, and so is
    an attribute that is a null reference.
    """
    out = {
        key: _translate_value(value, path)
        for key, value in attributes.items()
        if key not in ("links_references", "zarr_conventions") and value is not None
    }
    others = [c for c in attributes.get("zarr_conventions", []) if c.get("name") not in _LINKS_CONVENTIONS]
    if others:
        out["zarr_conventions"] = others
    return out


def _links(attributes: dict, path: str) -> list[dict]:
    links = attributes.get("links_references", {}).get("links", {})
    return [{"name": name, **_reference(link["ref"], path)} for name, link in links.items()]

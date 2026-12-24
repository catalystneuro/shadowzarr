"""generate_rfs(parser="virtualizarr") describes a file as shadowzarr's own parser does."""

import functools
import http.server
import json
import threading

import h5py
import numpy as np
import pytest

pytest.importorskip("virtualizarr")

from shadowzarr import generate_rfs, open_rfs


@pytest.fixture(scope="module")
def h5_path(tmp_path_factory):
    # A userblock moves everything in the file, as in MATLAB files
    path = str(tmp_path_factory.mktemp("h5") / "with space.h5")
    rng = np.random.default_rng(0)
    text = h5py.string_dtype()
    with h5py.File(path, "w", userblock_size=512) as f:
        f.attrs["title"] = "a file"
        specs = f.create_group("specifications")
        specs.create_dataset("core/2.0/namespace", data=np.array(['{"namespaces": []}'], dtype=text))
        f.attrs[".specloc"] = specs.ref

        numbers = f.create_group("numbers")
        numbers["scalar"] = 1.5
        numbers["flag"] = True
        numbers["big_endian"] = np.arange(20, dtype=">i4")
        numbers.create_dataset("empty", shape=(0, 3), dtype="int16", chunks=(2, 3), maxshape=(None, 3))
        numbers.create_dataset("few_chunks", data=rng.integers(0, 9, (30, 7)), chunks=(8, 4), compression="gzip")
        partly = numbers.create_dataset("partly_written", shape=(100,), chunks=(10,), dtype="f4", fillvalue=-1)
        partly[20:30] = 5
        numbers.create_dataset("chunked", data=rng.random((3000, 4)), chunks=(500, 4), compression="gzip", shuffle=True)
        numbers["contiguous"] = rng.random((5000, 7))
        numbers["contiguous"].attrs.update({"rate": np.nan, "one": np.array([3]), "names": np.array(["a"], dtype=text)})
        numbers["big_endian_contiguous"] = rng.random(5000).astype(">f8")

        words = f.create_group("words")
        words["variable"] = np.array(["é", "", "b" * 6000], dtype=text)
        words["fixed"] = np.array([b"abc", b"d"])
        words["scalar"] = "one"
        words["many_fixed"] = np.array([b"abc", b"d"] * 1000)

        f["soft"] = h5py.SoftLink("/numbers/chunked")
        words["relative"] = h5py.SoftLink("variable")
        target = numbers["chunked"]
        numbers.attrs["target"] = target.ref
        f.create_dataset("refs", data=[target.ref, words.ref], dtype=h5py.ref_dtype)
        rows = np.array([(1, target.ref), (2, words.ref)], dtype=[("n", "<i4"), ("node", h5py.ref_dtype)])
        f["rows"] = rows
        f["plain_rows"] = np.array([(1, 2.0, b"x")] * 1500, dtype=[("n", "<i4"), ("v", "<f8"), ("s", "S3")])
    return path


def _nodes(rfs):
    return {k[: -len("zarr.json")].rstrip("/"): json.loads(v) for k, v in rfs["refs"].items() if k.endswith("zarr.json")}


@pytest.mark.parametrize("contiguous_chunk_bytes", [None, 20_000])
@pytest.mark.parametrize("chunk_index_threshold", [None, 3])
def test_same_as_shadowzarr_parser(h5_path, contiguous_chunk_bytes, chunk_index_threshold):
    options = {"contiguous_chunk_bytes": contiguous_chunk_bytes, "chunk_index_threshold": chunk_index_threshold}
    expected = generate_rfs(h5_path, parser="shadowzarr", **options)
    rfs = generate_rfs(h5_path, parser="virtualizarr", **options)
    nodes, expected_nodes = _nodes(rfs), _nodes(expected)
    assert set(nodes) == set(expected_nodes)
    for path, node in nodes.items():
        assert node["attributes"] == expected_nodes[path]["attributes"], path
        if node["node_type"] == "array":
            for key in ("shape", "data_type", "chunk_grid"):
                assert node[key] == expected_nodes[path][key], (path, key)
    # the same chunks, at the same places in the file
    assert {k: v for k, v in rfs["refs"].items() if k.split("/")[-1] != "zarr.json"} == {
        k: v for k, v in expected["refs"].items() if k.split("/")[-1] != "zarr.json"
    }
    gen, expected_gen = (sorted(r.get("gen", []), key=lambda entry: entry["key"]) for r in (rfs, expected))
    assert gen == expected_gen
    assert set(rfs.get("indexes", {})) == set(expected.get("indexes", {}))
    for path, entry in rfs.get("indexes", {}).items():
        assert entry["url"] == expected["indexes"][path]["url"]
        np.testing.assert_array_equal(entry["index"], expected["indexes"][path]["index"])

    # and the same values
    root, expected_root = open_rfs(rfs), open_rfs(expected)
    for path, node in nodes.items():
        if node["node_type"] == "array":
            np.testing.assert_array_equal(root[path][...], expected_root[path][...], err_msg=path)


@pytest.mark.parametrize("userblock", [0, pytest.param(512, marks=pytest.mark.xfail(
    raises=ValueError, reason="HDFParser takes the offset HDF5 2 gives for a dataset with no storage as real"))])
def test_contiguous_dataset_with_no_storage(tmp_path, userblock):
    path = str(tmp_path / "empty.h5")
    with h5py.File(path, "w", userblock_size=userblock) as f:
        f["empty"] = np.zeros((0, 3), dtype="int16")
        f.create_dataset("never_written", shape=(5,), dtype="int16", fillvalue=7)
    root = open_rfs(generate_rfs(path, parser="virtualizarr"))
    assert root["empty"].shape == (0, 3)
    assert root["never_written"][...].tolist() == [7] * 5


def test_second_hard_link_is_a_link(tmp_path):
    path = str(tmp_path / "hard.h5")
    with h5py.File(path, "w") as f:
        f["a/data"] = np.arange(3)
        f["b"] = f["a"]
    root = _nodes(generate_rfs(path, parser="virtualizarr"))[""]
    assert root["attributes"]["_LINKS"] == [{"name": "b", "source": ".", "path": "/a"}]


def test_dimension_names_are_kept(tmp_path):
    path = str(tmp_path / "scales.h5")
    with h5py.File(path, "w") as f:
        f["x"] = np.arange(3.0)
        f["x"].make_scale("x")
        f["data"] = np.arange(3)
        f["data"].dims[0].attach_scale(f["x"])
        f["other"] = np.arange(3)
    nodes = _nodes(generate_rfs(path, parser="virtualizarr"))
    assert nodes["data"]["dimension_names"] == ["x"]
    assert "dimension_names" not in nodes["other"]


def test_remote_file_and_local_copy(h5_path):
    directory, _, name = h5_path.rpartition("/")

    class Handler(http.server.SimpleHTTPRequestHandler):
        def log_message(self, *args):
            pass

    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), functools.partial(Handler, directory=directory))
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        url = f"http://127.0.0.1:{server.server_port}/{name.replace(' ', '%20')}"
        rfs = generate_rfs(url, local_hdf5_path=h5_path, parser="virtualizarr", record_sources=False)
    finally:
        server.shutdown()
    template = rfs["refs"]["numbers/chunked/c/0/0"][0]
    assert rfs.get("templates", {}).get(template.strip("{}"), template) == url


def test_options_that_do_not_apply(h5_path):
    with h5py.File(h5_path) as f, pytest.raises(ValueError, match="h5f"):
        generate_rfs(h5_path, h5f=f, parser="virtualizarr")
    with pytest.raises(ValueError, match="parser must be"):
        generate_rfs(h5_path, parser="other")

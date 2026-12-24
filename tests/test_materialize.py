"""materialize: write the data a reference file system points at into a Zarr store or an HDF5 file."""

import json
from datetime import datetime, timezone

import numpy as np
import pytest
import zarr

from shadowzarr import RfsBuilder, VirtualArray, materialize, open_rfs, write_rfs


@pytest.fixture
def virtual(tmp_path):
    """References to a slowly varying recording of 16 channels and a sync channel, and a small stored array."""
    x = np.cumsum(np.random.default_rng(0).integers(-3, 4, (50_000, 17)), axis=0).astype("<i2")
    (tmp_path / "raw.bin").write_bytes(b"\0" * 12 + x.tobytes())
    raw = VirtualArray.contiguous(str(tmp_path / "raw.bin"), shape=x.shape, dtype="<i2", offset=12)
    builder = RfsBuilder()
    builder.add_group("", {"session": "a"})
    builder.add_group("acquisition")
    raw[:, :16].add_to(builder, "acquisition/signal", attributes={"unit": "uV"}, dimension_names=["time", "channel"])
    raw[:, 16].add_to(builder, "acquisition/sync")
    builder.add_array("labels", shape=[4], data_type="uint8", chunk_shape=[4], codecs=[{"name": "bytes"}])
    builder.add_inline_chunk("labels", (0,), bytes([3, 1, 4, 1]))
    return builder.build(), x


def test_materialize(virtual, tmp_path):
    rfs, x = virtual
    report = materialize(rfs, str(tmp_path / "real.zarr"), chunk_bytes=2**18)

    # An ordinary Zarr store, with no references and nothing specific to shadowzarr
    root = zarr.open_group(str(tmp_path / "real.zarr"), mode="r")
    assert dict(root.attrs) == {"session": "a"}
    signal = root["acquisition/signal"]
    np.testing.assert_array_equal(signal[...], x[:, :16])
    np.testing.assert_array_equal(root["acquisition/sync"][...], x[:, 16])
    np.testing.assert_array_equal(root["labels"][...], [3, 1, 4, 1])
    assert signal.attrs["unit"] == "uV" and signal.metadata.dimension_names == ("time", "channel")
    assert signal.chunks[1] == 16 and signal.chunks[0] * 32 <= 2**18
    assert len(signal.metadata.codecs) == 2  # bytes and a compressor

    assert set(report) == {"acquisition/signal", "acquisition/sync"}
    assert report["acquisition/signal"]["nbytes"] == x[:, :16].nbytes
    assert report["acquisition/signal"]["nbytes_stored"] < x[:, :16].nbytes

    # The source file is no longer needed
    (tmp_path / "raw.bin").unlink()
    np.testing.assert_array_equal(signal[40_000:40_010], x[40_000:40_010, :16])


def test_from_a_written_file_into_a_store(virtual, tmp_path):
    rfs, x = virtual
    write_rfs(rfs, str(tmp_path / "virtual.shadowzarr"))
    store = zarr.storage.MemoryStore()
    materialize(str(tmp_path / "virtual.shadowzarr"), store, verify=True)
    np.testing.assert_array_equal(zarr.open_group(store, mode="r")["acquisition/signal"][...], x[:, :16])


def test_layout(virtual, tmp_path):
    """A layout function chooses how each array is stored, or leaves its chunks as they are."""
    rfs, x = virtual
    seen = []

    def layout(path, array):
        seen.append((path, array.shape))
        if path == "acquisition/sync":
            return None
        return {"chunks": (1000, 4), "compressors": None}

    report = materialize(rfs, str(tmp_path / "real.zarr"), layout=layout)
    assert sorted(seen) == [("acquisition/signal", (50_000, 16)), ("acquisition/sync", (50_000,))]
    root = zarr.open_group(str(tmp_path / "real.zarr"), mode="r")
    signal, sync = root["acquisition/signal"], root["acquisition/sync"]
    assert signal.chunks == (1000, 4) and len(signal.metadata.codecs) == 1
    np.testing.assert_array_equal(signal[...], x[:, :16])
    # Copied as stored: the same chunks as the references had, holding only the selected bytes
    assert sync.chunks == open_rfs(rfs)["acquisition/sync"].chunks and "acquisition/sync" not in report
    np.testing.assert_array_equal(sync[...], x[:, 16])


def test_slabs_smaller_than_the_array(virtual, tmp_path):
    rfs, x = virtual
    materialize(rfs, str(tmp_path / "real.zarr"), chunk_bytes=2**16, slab_bytes=2**18, verify=True)
    np.testing.assert_array_equal(zarr.open_group(str(tmp_path / "real.zarr"))["acquisition/signal"][...], x[:, :16])


def test_virtual_nwb(tmp_path):
    """A virtual NWB file becomes an ordinary NWB Zarr file that hdmf-zarr reads from its directory."""
    pynwb = pytest.importorskip("pynwb")
    pytest.importorskip("hdmf_zarr.nwb")
    from hdmf_zarr import NWBZarrIO

    from shadowzarr.nwb import write_virtual_nwb

    x = np.cumsum(np.random.default_rng(1).integers(-3, 4, (40_000, 8)), axis=0).astype("<i2")
    (tmp_path / "raw.bin").write_bytes(x.tobytes())
    raw = VirtualArray.contiguous(str(tmp_path / "raw.bin"), shape=x.shape, dtype="<i2")
    nwbfile = pynwb.NWBFile(
        session_description="s", identifier="i", session_start_time=datetime(2026, 1, 1, tzinfo=timezone.utc)
    )
    nwbfile.add_acquisition(pynwb.TimeSeries(name="raw", data=raw.placeholder(), unit="V", rate=30000.0))
    nwbfile.add_acquisition(pynwb.TimeSeries(name="position", data=np.arange(10.0), unit="m", rate=1.0))
    rfs = write_virtual_nwb(nwbfile)

    materialize(rfs, str(tmp_path / "session.nwb.zarr"), chunk_bytes=2**16)
    (tmp_path / "raw.bin").unlink()
    with NWBZarrIO(str(tmp_path / "session.nwb.zarr"), mode="r") as io:
        read = io.read()
        data = read.acquisition["raw"].data
        np.testing.assert_array_equal(data[...], x)
        np.testing.assert_array_equal(read.acquisition["position"].data[...], np.arange(10.0))
        assert pynwb.validate(io=io) == []
    # hdmf-zarr keeps a copy of each array's metadata in the root, which describes the new chunks
    root = json.loads((tmp_path / "session.nwb.zarr" / "zarr.json").read_text())
    stored = root["consolidated_metadata"]["metadata"]["acquisition/raw/data"]
    assert stored["chunk_grid"]["configuration"]["chunk_shape"] == list(data.chunks)
    assert len(stored["codecs"]) == 2


def test_transposed_array(tmp_path):
    """What is written has the array's own axis order and no transpose codec."""
    x = np.random.default_rng(2).integers(0, 4000, (40, 6, 8)).astype("<u2")
    (tmp_path / "movie.bin").write_bytes(x.tobytes())
    movie = VirtualArray.contiguous(str(tmp_path / "movie.bin"), shape=x.shape, dtype="<u2", chunk_bytes=960)
    builder = RfsBuilder()
    builder.add_group("")
    movie.transpose(0, 2, 1).add_to(builder, "movie")
    materialize(builder.build(), str(tmp_path / "real.zarr"))
    written = zarr.open_group(str(tmp_path / "real.zarr"), mode="r")["movie"]
    assert written.shape == (40, 8, 6) and "transpose" not in json.dumps(written.metadata.to_dict()["codecs"])
    np.testing.assert_array_equal(written[...], x.transpose(0, 2, 1))


def _nwbfile(pynwb):
    return pynwb.NWBFile(
        session_description="s", identifier="i", session_start_time=datetime(2026, 1, 1, tzinfo=timezone.utc)
    )


@pytest.fixture
def virtual_nwb(tmp_path):
    """A virtual NWB file with a big-endian recording, an axis swap, and a small dataset of its own."""
    pynwb = pytest.importorskip("pynwb")
    pytest.importorskip("hdmf_zarr.nwb")
    from shadowzarr.nwb import write_virtual_nwb

    x = np.cumsum(np.random.default_rng(3).integers(-3, 4, (40_000, 8)), axis=0).astype(">i2")
    (tmp_path / "raw.bin").write_bytes(x.tobytes())
    raw = VirtualArray.contiguous(str(tmp_path / "raw.bin"), shape=x.shape, dtype=">i2")
    nwbfile = _nwbfile(pynwb)
    nwbfile.add_acquisition(pynwb.TimeSeries(name="raw", data=raw.placeholder(), unit="V", rate=30000.0))
    nwbfile.add_acquisition(pynwb.TimeSeries(name="swapped", data=raw.transpose(1, 0).placeholder(), unit="V", rate=1.0))
    nwbfile.add_acquisition(pynwb.TimeSeries(name="position", data=np.arange(10.0), unit="m", rate=1.0))
    return write_virtual_nwb(nwbfile), x


def test_nwb_as_hdf5(virtual_nwb, tmp_path):
    """A virtual NWB file becomes an HDF5 file that pynwb reads, chunked and compressed."""
    import h5py
    import pynwb

    rfs, x = virtual_nwb
    path = str(tmp_path / "session.nwb")
    report = materialize(rfs, path, chunk_bytes=2**16, slab_bytes=2**18, verify=True)
    (tmp_path / "raw.bin").unlink()
    with pynwb.NWBHDF5IO(path, mode="r") as io:
        read = io.read()
        np.testing.assert_array_equal(read.acquisition["raw"].data[...], x)
        np.testing.assert_array_equal(read.acquisition["swapped"].data[...], x.T)
        np.testing.assert_array_equal(read.acquisition["position"].data[...], np.arange(10.0))
        assert pynwb.validate(io=io) == []
    with h5py.File(path, "r") as f:
        raw = f["acquisition/raw/data"]
        assert raw.dtype.kind == "i" and raw.dtype.itemsize == 2
        assert (raw.compression, raw.shuffle) == ("gzip", True)
        assert raw.chunks[1] == 8 and raw.chunks[0] * 16 <= 2**16
        assert set(report) == {"acquisition/raw/data", "acquisition/swapped/data"}
        assert report["acquisition/raw/data"] == {"nbytes": x.nbytes, "nbytes_stored": raw.id.get_storage_size()}
        assert raw.id.get_storage_size() < x.nbytes


def test_nwb_as_hdf5_layout(virtual_nwb, tmp_path):
    import h5py

    rfs, x = virtual_nwb

    def layout(path, array):
        return {"chunks": (1000, 4), "compression": "lzf"} if path == "acquisition/raw/data" else None

    materialize(rfs, tmp_path / "session.file", format="hdf5", layout=layout)
    with h5py.File(tmp_path / "session.file", "r") as f:
        raw, swapped = f["acquisition/raw/data"], f["acquisition/swapped/data"]
        assert (raw.chunks, raw.compression, raw.shuffle) == ((1000, 4), "lzf", True)
        assert (swapped.chunks, swapped.compression) == (None, None)
        np.testing.assert_array_equal(raw[...], x)
        np.testing.assert_array_equal(swapped[...], x.T)


def test_format(virtual, tmp_path):
    """The path's ending chooses the format, and format= overrides it."""
    rfs, x = virtual
    materialize(rfs, str(tmp_path / "zarr.h5"), format="zarr")
    np.testing.assert_array_equal(zarr.open_group(str(tmp_path / "zarr.h5"), mode="r")["acquisition/sync"][...], x[:, 16])
    with pytest.raises(ValueError, match="format must be"):
        materialize(rfs, str(tmp_path / "a"), format="n5")
    with pytest.raises(ValueError, match="Only an NWB file"):
        materialize(rfs, str(tmp_path / "session.h5"))
    assert not (tmp_path / "session.h5").exists()


def test_hdf5_file_is_never_replaced_or_left_incomplete(virtual_nwb, tmp_path):
    rfs, _ = virtual_nwb
    path = tmp_path / "session.nwb"
    path.write_bytes(b"source")
    with pytest.raises(FileExistsError, match="could be a file the references point at"):
        materialize(rfs, str(path))
    assert path.read_bytes() == b"source"

    (tmp_path / "raw.bin").unlink()
    with pytest.raises(Exception):  # noqa: B017  the source file is gone, so its data cannot be copied
        materialize(rfs, str(tmp_path / "partial.nwb"))
    assert not (tmp_path / "partial.nwb").exists()


def test_hdf5_round_trip(tmp_path):
    """An NWB file in HDF5, referenced and written as HDF5 again, keeps its links, references, and growable tables."""
    import h5py

    pynwb = pytest.importorskip("pynwb")
    pytest.importorskip("hdmf_zarr.nwb")
    from shadowzarr import generate_rfs

    rng = np.random.default_rng(4)
    nwbfile = _nwbfile(pynwb)
    series = pynwb.TimeSeries(name="x", data=rng.normal(size=(5000, 3)), timestamps=np.arange(5000.0), unit="m")
    nwbfile.add_acquisition(series)
    nwbfile.add_acquisition(pynwb.TimeSeries(name="linked", data=series, timestamps=series, unit="m"))
    for _ in range(20):
        nwbfile.add_unit(spike_times=np.sort(rng.random(400)))
    source, target = str(tmp_path / "source.nwb"), str(tmp_path / "target.nwb")
    with pynwb.NWBHDF5IO(source, mode="w") as io:
        io.write(nwbfile)

    report = materialize(generate_rfs(source), target, verify=True)
    assert set(report) >= {"acquisition/x/data", "units/spike_times"}
    with pynwb.NWBHDF5IO(target, mode="r") as io:
        io.read()
        assert pynwb.validate(io=io) == []
    with h5py.File(source, "r") as a, h5py.File(target, "r") as b:
        for name in ("acquisition/x/data", "acquisition/x/timestamps", "units/spike_times", "units/spike_times_index"):
            np.testing.assert_array_equal(b[name][...], a[name][...])
            assert b[name].dtype == a[name].dtype and b[name].maxshape == a[name].maxshape
        assert b["acquisition/linked/data"].id == b["acquisition/x/data"].id
        assert b[b["units/spike_times_index"].attrs["target"]].name == "/units/spike_times"

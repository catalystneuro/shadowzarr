"""Tests for the NEO raw reader generator."""

import os
from types import SimpleNamespace

import numpy as np
import pytest

neo_rawio = pytest.importorskip("neo.rawio")

from neo.rawio.baserawio import (  # noqa: E402
    _signal_buffer_dtype,
    _signal_channel_dtype,
    _signal_stream_dtype,
)

from shadowzarr import RfsBuilder, generate_rfs_neo, open_rfs, write_rfs  # noqa: E402


def _columns(spec):
    if spec is None:
        return slice(None)
    if isinstance(spec, dict):
        return slice(spec["start"], spec["stop"], spec["step"])
    return spec


@pytest.fixture
def raw_file(tmp_path):
    x = np.random.default_rng(0).integers(-2000, 2000, (50_000, 3)).astype("<i2")
    path = tmp_path / "recording.raw"
    path.write_bytes(b"\0" * 64 + x.tobytes())
    return str(path), x


def test_raw_binary_signal(raw_file):
    path, x = raw_file
    reader = neo_rawio.RawBinarySignalRawIO(
        filename=path, dtype="int16", sampling_rate=30000.0, nb_channel=3, signal_gain=0.195, bytesoffset=64
    )
    rfs = generate_rfs_neo(reader, chunk_bytes=6000)  # 1,000 samples per chunk
    (entry,) = rfs["gen"]
    assert entry["dimensions"] == {"i": {"stop": 50}}
    root = open_rfs(rfs)
    assert root.attrs["neo"]["rawio"] == "RawBinarySignalRawIO"
    arr = root["0"]
    assert arr.metadata.dimension_names == ("time", "channel")
    (stream,) = arr.attrs["neo"]["streams"]
    assert stream["sampling_rate"] == 30000.0 and stream["gain"] == [0.195] * 3 and stream["columns"] is None
    np.testing.assert_array_equal(arr[...], x)
    np.testing.assert_array_equal(arr[12_345:23_456, 1], x[12_345:23_456, 1])
    np.testing.assert_array_equal(arr[...], reader.get_analogsignal_chunk(0, 0, stream_index=0))


def test_url_for_and_written_forms(raw_file, tmp_path):
    path, x = raw_file
    reader = neo_rawio.RawBinarySignalRawIO(filename=path, dtype="int16", nb_channel=3, bytesoffset=64)
    rfs = generate_rfs_neo(reader, chunk_bytes=6000, url_for=lambda p: p, record_sources=False)
    write_rfs(rfs, str(tmp_path / "rec.shadowzarr"))
    np.testing.assert_array_equal(open_rfs(str(tmp_path / "rec.shadowzarr"))["0"][...], x)
    hosted = generate_rfs_neo(reader, url_for=lambda p: "https://example.org/data/recording.raw", record_sources=False)
    assert {v[0] for v in hosted["refs"].values() if isinstance(v, list)} == {"https://example.org/data/recording.raw"}


def test_neuroscope(tmp_path):
    x = np.random.default_rng(1).integers(-2000, 2000, (20_000, 4)).astype("<i2")
    (tmp_path / "session.dat").write_bytes(x.tobytes())
    (tmp_path / "session.xml").write_text(
        "<?xml version='1.0'?><parameters><acquisitionSystem>"
        "<nBits>16</nBits><nChannels>4</nChannels><samplingRate>20000</samplingRate>"
        "<voltageRange>20</voltageRange><amplification>1000</amplification><offset>0</offset>"
        "</acquisitionSystem><anatomicalDescription><channelGroups><group>"
        + "".join(f"<channel>{i}</channel>" for i in range(4))
        + "</group></channelGroups></anatomicalDescription></parameters>"
    )
    reader = neo_rawio.NeuroScopeRawIO(filename=str(tmp_path / "session"))
    root = open_rfs(generate_rfs_neo(reader, chunk_bytes=8192))
    (name,) = root.array_keys()
    np.testing.assert_array_equal(root[name][...], x)
    np.testing.assert_array_equal(root[name][...], reader.get_analogsignal_chunk(0, 0, stream_index=0))


class FakeReader:
    """Two segments, one buffer holding two streams, one buffer only in segment 1."""

    def __init__(self, tmp_path):
        rng = np.random.default_rng(2)
        self.data = {}
        self.desc = {}
        for seg in (0, 1):
            x = rng.integers(0, 1000, (3000 + seg * 500, 5)).astype("<u2")
            path = tmp_path / f"seg{seg}.bin"
            path.write_bytes(b"H" * 10 + x.tobytes())
            self.data[(seg, "main")] = x
            self.desc[(seg, "main")] = {
                "type": "raw", "file_path": str(path), "dtype": "uint16", "order": "C",
                "file_offset": 10, "shape": x.shape,
            }
        aux = rng.standard_normal((700, 1)).astype("<f4")
        aux_path = tmp_path / "aux.bin"
        aux_path.write_bytes(aux.tobytes())
        self.data[(1, "aux")] = aux
        self.desc[(1, "aux")] = {
            "type": "raw", "file_path": str(aux_path), "dtype": "float32", "order": "C",
            "file_offset": 0, "shape": aux.shape,
        }
        self.header = None
        self._stream_buffer_slice = {"ap": slice(0, 4), "sync": [4], "aux": None}

    def parse_header(self):
        buffers = np.array([("Main", "main"), ("Aux", "aux")], dtype=_signal_buffer_dtype)
        streams = np.array(
            [("AP", "ap", "main"), ("Sync", "sync", "main"), ("Aux", "aux", "aux")], dtype=_signal_stream_dtype
        )
        chans = [(f"ch{i}", str(i), 30000.0, "uint16", "uV", 0.5, 0.0, "ap", "main") for i in range(4)]
        chans.append(("sync", "4", 30000.0, "uint16", "", 1.0, 0.0, "sync", "main"))
        chans.append(("aux0", "5", 1000.0, "float32", "V", 1.0, 0.0, "aux", "aux"))
        self.header = {
            "signal_buffers": buffers,
            "signal_streams": streams,
            "signal_channels": np.array(chans, dtype=_signal_channel_dtype),
        }

    def has_buffer_description_api(self):
        return True

    def block_count(self):
        return 1

    def segment_count(self, block_index):
        return 2

    def get_signal_t_start(self, block_index, seg_index, stream_index=None):
        return 10.0 * seg_index

    def get_analogsignal_buffer_description(self, block_index, seg_index, buffer_id):
        return self.desc[(seg_index, buffer_id)]  # KeyError when the buffer is not in the segment


def test_segments_and_streams(tmp_path):
    reader = FakeReader(tmp_path)
    root = open_rfs(generate_rfs_neo(reader, chunk_bytes=1000))
    assert sorted(root.group_keys()) == ["block0"]
    assert sorted(root["block0/segment0"].array_keys()) == ["main"]
    assert sorted(root["block0/segment1"].array_keys()) == ["aux", "main"]
    for seg in (0, 1):
        arr = root[f"block0/segment{seg}/main"]
        np.testing.assert_array_equal(arr[...], reader.data[(seg, "main")])
        streams = {s["id"]: s for s in arr.attrs["neo"]["streams"]}
        assert streams["ap"]["columns"] == {"start": 0, "stop": 4, "step": None}
        assert streams["sync"]["columns"] == [4]
        assert streams["ap"]["t_start"] == 10.0 * seg
        ap = np.asarray(arr[...])[:, _columns(streams["ap"]["columns"])]
        np.testing.assert_array_equal(ap, reader.data[(seg, "main")][:, :4])
    np.testing.assert_array_equal(root["block0/segment1/aux"][...], reader.data[(1, "aux")])


def test_reader_without_buffer_api(tmp_path):
    reader = FakeReader(tmp_path)
    reader.has_buffer_description_api = lambda: False
    with pytest.raises(ValueError, match="does not describe its signal buffers"):
        generate_rfs_neo(reader)


def test_unsupported_layout(tmp_path):
    reader = FakeReader(tmp_path)
    reader.desc[(0, "main")]["order"] = "F"
    with pytest.raises(NotImplementedError, match="C order"):
        generate_rfs_neo(reader)


def _write_edf(path, signals, n_records):
    """A minimal EDF file. signals maps each label to its samples, with the same number in every record."""

    def field(value, width):
        return str(value).ljust(width).encode("ascii")

    per_record = {label: len(values) // n_records for label, values in signals.items()}
    n = len(signals)
    header = field("0", 8) + field("", 80) + field("", 80) + field("01.01.26", 8) + field("00.00.00", 8)
    header += field(256 * (n + 1), 8) + field("", 44) + field(n_records, 8) + field(1, 8) + field(n, 4)
    for values, width in [
        (list(signals), 16),
        ([""] * n, 80),
        (["uV"] * n, 8),
        ([-1000] * n, 8),
        ([1000] * n, 8),
        ([-32768] * n, 8),
        ([32767] * n, 8),
        ([""] * n, 80),
        (list(per_record.values()), 8),
        ([""] * n, 32),
    ]:
        header += b"".join(field(value, width) for value in values)
    records = b"".join(
        np.asarray(values[r * per_record[label] : (r + 1) * per_record[label]], dtype="<i2").tobytes()
        for r in range(n_records)
        for label, values in signals.items()
    )
    with open(path, "wb") as f:
        f.write(header + records)


class _EdfReader:
    """What _edf_stream uses of NEO's EDF reader: the file, and which signals each stream holds."""

    def __init__(self, filename, streams, sizes):
        self.filename, self.stream_idx_to_chidx, self._sizes = filename, streams, sizes
        self.header = {"signal_streams": np.array([(str(i),) for i in streams], dtype=[("id", "U8")])}

    def get_signal_size(self, block_index, seg_index, stream_index):
        return self._sizes[stream_index]


def test_edf_layout(tmp_path):
    """Signals of one rate that are apart in a record, and annotation channels, which the library skips."""
    from shadowzarr.neo_rawio import _edf_signals, _edf_stream

    rng = np.random.default_rng(14)
    n_records = 6
    signals = {
        "fast 1": rng.integers(-3000, 3000, 40 * n_records),
        "slow 1": rng.integers(-3000, 3000, 5 * n_records),
        "EDF Annotations": np.zeros(10 * n_records, dtype=int),
        "fast 2": rng.integers(-3000, 3000, 40 * n_records),
        "fast 3": rng.integers(-3000, 3000, 40 * n_records),
        "slow 2": rng.integers(-3000, 3000, 5 * n_records),
    }
    path = str(tmp_path / "recording.edf")
    _write_edf(path, signals, n_records)

    header_size, record_size, count, layout = _edf_signals(path)
    assert (header_size, record_size, count) == (256 * 7, 2 * (40 + 5 + 10 + 40 + 40 + 5), n_records)
    assert layout[3] == ("fast 2", 40, 2 * 55)

    # NEO numbers the signals without the annotations: fast 1, slow 1, fast 2, fast 3, slow 2
    reader = _EdfReader(path, {0: np.array([0, 2, 3]), 1: np.array([1, 4]), 2: np.array([2, 3])}, [240, 30, 240])

    def read(stream):
        array = _edf_stream(reader, 0, 0, str(stream), lambda p: p, 2**20)
        builder = RfsBuilder()
        builder.add_group("")
        array.add_to(builder, "data")
        return array, open_rfs(builder.build())["data"][...]

    # Apart in the record: a chunk for each record of each signal
    array, values = read(0)
    assert array.chunk_shape == (40, 1) and [c["name"] for c in array.codecs] == ["bytes"]
    np.testing.assert_array_equal(values, np.stack([signals["fast 1"], signals["fast 2"], signals["fast 3"]], axis=1))
    array, values = read(1)
    np.testing.assert_array_equal(values, np.stack([signals["slow 1"], signals["slow 2"]], axis=1))
    # Next to one another: one chunk for each record, channels by samples, transposed
    array, values = read(2)
    assert array.chunk_shape == (40, 2) and [c["name"] for c in array.codecs] == ["transpose", "bytes"]
    np.testing.assert_array_equal(values, np.stack([signals["fast 2"], signals["fast 3"]], axis=1))

    with open(path, "r+b") as f:
        f.seek(192)
        f.write(b"EDF+D")
    with pytest.raises(NotImplementedError, match="discontinuous"):
        _edf_signals(path)


def test_own_path_of_a_linked_file(tmp_path):
    """A memory map of a link can name the link's target. The recording's own path is found again."""
    from shadowzarr.neo_rawio import _own_path

    store, recording = tmp_path / "store", tmp_path / "recording"
    store.mkdir()
    recording.mkdir()
    (store / "object-1").write_bytes(b"\0" * 8)
    (recording / "channel.dat").symlink_to(store / "object-1")
    (recording / "plain.dat").write_bytes(b"\1" * 8)
    resolved = os.path.realpath(recording / "channel.dat")
    assert resolved.endswith("object-1")
    assert _own_path(resolved, str(recording)) == str(recording / "channel.dat")
    assert _own_path(str(recording / "plain.dat"), str(recording)) == os.path.realpath(recording / "plain.dat")
    # A file that is not in the folder, or no folder to look in
    assert _own_path(str(store / "other"), str(recording)) == str(store / "other")
    assert _own_path(resolved, None) == resolved


def _blackrock_reader(tmp_path, header):
    """What the bridge reads from a Blackrock reader, for a segment described the way header does."""
    return SimpleNamespace(
        _filenames={"nsx": str(tmp_path / "rec")},
        _nsx_data_header={2: [header]},
        _nsx_basic_header={2: {"channel_count": 3}},
    )


@pytest.mark.parametrize("packet_size", [None, 14])
@pytest.mark.parametrize("key", ["memmap_kwargs", "memmap_specs"])
def test_blackrock_segment_locations(tmp_path, key, packet_size):
    """NEO 0.14.6 says where a segment is with one dictionary, and later versions with a list of them."""
    from shadowzarr import RfsBuilder
    from shadowzarr.neo_rawio import _blackrock_stream

    samples = np.arange(30, dtype="<i2").reshape(10, 3)
    where = {"dtype": "int16", "offset": 9, "num_samples": 10, "num_channels": 3}
    if packet_size is None:
        body = samples.tobytes()
    else:
        where |= {"packet_size": packet_size, "item_offset": 8}
        body = b"".join(b"\xff" * 8 + row.tobytes() for row in samples)
    (tmp_path / "rec.ns2").write_bytes(b"\xff" * 9 + body)
    reader = _blackrock_reader(tmp_path, {key: where if key == "memmap_kwargs" else [where]})
    builder = RfsBuilder()
    builder.add_group("")
    _blackrock_stream(reader, 0, 0, "2", str, 2**20).add_to(builder, "a")
    np.testing.assert_array_equal(open_rfs(builder.build())["a"][...], samples)


def test_blackrock_merged_blocks_are_refused(tmp_path):
    """A segment NEO merged from several data blocks is not one array in the file."""
    from shadowzarr.neo_rawio import _blackrock_stream

    (tmp_path / "rec.ns2").write_bytes(bytes(200))
    blocks = [{"dtype": "int16", "offset": at, "num_samples": 10, "num_channels": 3} for at in (9, 78)]
    with pytest.raises(NotImplementedError, match="2 data blocks that NEO merged"):
        _blackrock_stream(_blackrock_reader(tmp_path, {"memmap_specs": blocks}), 0, 0, "2", str, 2**20)

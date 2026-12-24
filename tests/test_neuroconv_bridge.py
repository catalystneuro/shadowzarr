"""The NeuroConv bridge: the NWB files NeuroConv builds, with their signals as references.

The comparisons with NeuroConv need NeuroConv 0.11 or newer, the first release
that supports Zarr v3.
"""

import os
from datetime import datetime, timezone

import numpy as np
import pytest

pynwb = pytest.importorskip("pynwb")
pytest.importorskip("hdmf_zarr.nwb")

from hdmf.data_utils import DataChunkIterator  # noqa: E402
from hdmf_zarr import NWBZarrIO  # noqa: E402

from shadowzarr import RfsStore, open_rfs  # noqa: E402
from shadowzarr.neuroconv_bridge import NotVirtualizable, virtualize  # noqa: E402
from shadowzarr.nwb import write_virtual_nwb  # noqa: E402


def test_iterator_that_reads_no_file():
    """An iterator over values in memory cannot be referenced: an error, or with strict off, a copy."""
    nwbfile = pynwb.NWBFile(
        session_description="s", identifier="i", session_start_time=datetime(2026, 1, 1, tzinfo=timezone.utc)
    )
    data = DataChunkIterator(np.arange(20.0).reshape(10, 2))
    nwbfile.add_acquisition(pynwb.TimeSeries(name="computed", data=data, unit="V", rate=1.0))
    with pytest.raises(NotVirtualizable, match="does not read a SpikeInterface recording"):
        virtualize(nwbfile)
    assert virtualize(nwbfile, strict=False) == {}
    with NWBZarrIO(RfsStore(write_virtual_nwb(nwbfile)), mode="r") as io:
        np.testing.assert_array_equal(io.read().acquisition["computed"].data[...], np.arange(20.0).reshape(10, 2))


class _Pages:
    """What the bridge reads from one of roiextractors' TIFF extractors: a table of the page that holds each frame."""

    def __init__(self, file_paths, rows, shape, num_planes=1):
        table = np.zeros(len(rows), dtype=[("file_index", "u4"), ("IFD_index", "u4")])
        table["file_index"], table["IFD_index"] = zip(*rows)
        self._file_paths, self._frames_to_ifd_table = [str(p) for p in file_paths], table
        self.is_volumetric = num_planes > 1
        self._shape, self._num_planes = shape, num_planes

    def get_num_samples(self):
        return len(self._frames_to_ifd_table) // self._num_planes

    def get_num_planes(self):
        return self._num_planes

    def get_frame_shape(self):
        return self._shape


def _imaging_array(extractor, maxshape, dtype):
    from types import SimpleNamespace

    from shadowzarr.neuroconv_bridge import _array_for_imaging

    iterator = SimpleNamespace(imaging_extractor=extractor, maxshape=maxshape, dtype=np.dtype(dtype))
    return _array_for_imaging(iterator, None)


def _read(virtual):
    from shadowzarr import RfsBuilder

    builder = RfsBuilder()
    builder.add_group("")
    virtual.add_to(builder, "data")
    return open_rfs(builder.build())["data"][...]


class BinaryRecordingExtractor:
    """What virtualize uses of SpikeInterface's reader of plain binary files."""

    def __init__(self, path, n_samples, n_channels, dtype, file_offset, time_axis):
        segment = type("Segment", (), {})()
        segment.file_path, segment.num_channels, segment.dtype = path, n_channels, dtype
        segment.file_offset, segment.time_axis = file_offset, time_axis
        segment.get_num_samples = lambda: n_samples
        self._recording_segments = [segment]
        self._channel_ids = [f"ch{i}" for i in range(n_channels)]

    def get_channel_ids(self):
        return self._channel_ids


class WhiteMatterLike(BinaryRecordingExtractor):
    """A reader built on the binary one, as SpikeInterface's WhiteMatter reader is."""


@pytest.mark.parametrize("time_axis", [0, 1])
def test_binary_recording(tmp_path, time_axis):
    """Samples after a header in one file, with time along either axis, and a choice of channels."""
    x = np.random.default_rng(16).integers(-500, 500, (300, 6)).astype("<i2")
    path = tmp_path / "recording.bin"
    path.write_bytes(b"\0" * 8 + (x if time_axis == 0 else x.T).tobytes())
    recording = WhiteMatterLike(str(path), 300, 6, "int16", file_offset=8, time_axis=time_axis)

    def read(**kwargs):
        iterator = type("Iterator", (DataChunkIterator,), {})(data=iter([np.zeros((1, 1))]))
        iterator.recording = recording
        for name, value in kwargs.items():
            setattr(iterator, name, value)
        series = pynwb.TimeSeries(name="series", data=iterator, unit="V", rate=1.0)
        nwbfile = pynwb.NWBFile(
            session_description="s", identifier="i", session_start_time=datetime(2026, 1, 1, tzinfo=timezone.utc)
        )
        nwbfile.add_acquisition(series)
        (array,) = virtualize(nwbfile).values()
        return array, open_rfs(write_virtual_nwb(nwbfile))["acquisition/series/data"][...]

    array, values = read()
    assert array.shape == (300, 6)
    assert [codec["name"] for codec in array.codecs] == (["bytes"] if time_axis == 0 else ["transpose", "bytes"])
    np.testing.assert_array_equal(values, x)
    if time_axis == 0:
        _, values = read(channel_ids=["ch4", "ch1"])
        np.testing.assert_array_equal(values, x[:, [4, 1]])
    with pytest.raises(NotVirtualizable, match="do not match those the file holds"):
        read(channel_ids=["ch9"])
    with pytest.raises(NotVirtualizable, match="scaled values"):
        read(return_scaled=True)


def test_memory_mapped_array(tmp_path):
    """An iterator over a memory map of a file, as NeuroConv makes for a WAV file."""
    x = np.random.default_rng(17).integers(-500, 500, (400, 2)).astype("<i2")
    path = tmp_path / "sound.bin"
    path.write_bytes(b"RIFF" * 11 + x.tobytes())
    mapped = np.memmap(str(path), dtype="<i2", mode="c", offset=44, shape=(400, 2))

    def nwbfile_with(data, iterator_class=DataChunkIterator):
        iterator = iterator_class(data=data)
        nwbfile = pynwb.NWBFile(
            session_description="s", identifier="i", session_start_time=datetime(2026, 1, 1, tzinfo=timezone.utc)
        )
        nwbfile.add_acquisition(pynwb.TimeSeries(name="series", data=iterator, unit="V", rate=1.0))
        return nwbfile

    nwbfile = nwbfile_with(mapped)
    (array,) = virtualize(nwbfile).values()
    assert array.shape == (400, 2)
    np.testing.assert_array_equal(open_rfs(write_virtual_nwb(nwbfile))["acquisition/series/data"][...], x)
    # Values in memory, and a view that skips samples, are not what a file holds in order
    with pytest.raises(NotVirtualizable, match="memory-mapped file"):
        virtualize(nwbfile_with(np.array(mapped)))
    with pytest.raises(NotVirtualizable, match="whole rows in C order"):
        virtualize(nwbfile_with(mapped[:, ::-1]))
    # An iterator of another class may compute what it writes
    with pytest.raises(NotVirtualizable, match="memory-mapped file"):
        virtualize(nwbfile_with(mapped, type("Scaled", (DataChunkIterator,), {})))


def test_imaging_frames_from_tiff_pages(tmp_path):
    """Frames are picked out of the pages of several files, and come out as NeuroConv writes them."""
    tifffile = pytest.importorskip("tifffile")
    x = np.random.default_rng(0).integers(0, 4000, (2, 12, 48, 64)).astype("uint16")
    for i in range(2):
        tifffile.imwrite(tmp_path / f"part{i}.tif", x[i])
    paths = [tmp_path / "part0.tif", tmp_path / "part1.tif"]

    # one channel of two that alternate page by page, across both files
    rows = [(f, page) for f in range(2) for page in range(1, 12, 2)]
    array = _imaging_array(_Pages(paths, rows, (48, 64)), (12, 64, 48), "uint16")
    expected = np.concatenate([x[0, 1::2], x[1, 1::2]])
    np.testing.assert_array_equal(_read(array), expected.transpose(0, 2, 1))

    # volumes of three planes: (frame, width, height, plane)
    rows = [(f, page) for f in range(2) for page in range(12)]
    volumes = _imaging_array(_Pages(paths, rows, (48, 64), num_planes=3), (8, 64, 48, 3), "uint16")
    expected = x.reshape(8, 3, 48, 64).transpose(0, 3, 2, 1)
    np.testing.assert_array_equal(_read(volumes), expected)


def test_imaging_frames_from_several_extractors(tmp_path):
    """Extractors one after another in time, as for Bruker's one file per frame."""
    from types import SimpleNamespace

    tifffile = pytest.importorskip("tifffile")
    x = np.random.default_rng(1).integers(0, 4000, (5, 20, 30)).astype("uint16")
    parts = []
    for i in range(5):
        tifffile.imwrite(tmp_path / f"frame{i}.tif", x[i])
        parts.append(
            SimpleNamespace(
                file_path=tmp_path / f"frame{i}.tif", get_num_samples=lambda: 1, get_image_shape=lambda: (20, 30)
            )
        )
    extractor = SimpleNamespace(_imaging_extractors=parts, is_volumetric=False, get_frame_shape=lambda: (20, 30))
    array = _imaging_array(extractor, (5, 30, 20), "uint16")
    np.testing.assert_array_equal(_read(array), x.transpose(0, 2, 1))

    # the parts of an extractor of volumes may be its planes, so they are not read as frames in time
    extractor.is_volumetric = True
    with pytest.raises(NotVirtualizable, match="assembles volumes from several extractors"):
        _imaging_array(extractor, (5, 30, 20), "uint16")


def test_imaging_frames_that_cannot_be_referenced(tmp_path):
    tifffile = pytest.importorskip("tifffile")
    pytest.importorskip("imagecodecs")
    x = np.random.default_rng(2).integers(0, 4000, (4, 48, 64)).astype("uint16")
    with tifffile.TiffWriter(tmp_path / "compressed.tif") as writer:
        for frame in x:
            writer.write(frame, compression="zlib", contiguous=False)
    tifffile.imwrite(tmp_path / "plain.tif", x, photometric="minisblack")
    rows = [(0, page) for page in range(4)]

    with pytest.raises(NotVirtualizable, match="compressed or stored in several pieces"):
        _imaging_array(_Pages([tmp_path / "compressed.tif"], rows, (48, 64)), (4, 64, 48), "uint16")
    # an extractor that takes part of each page
    with pytest.raises(NotVirtualizable, match="part of a page"):
        _imaging_array(_Pages([tmp_path / "plain.tif"], rows, (40, 64)), (4, 64, 40), "uint16")
    with pytest.raises(NotVirtualizable, match="has no page 7"):
        _imaging_array(_Pages([tmp_path / "plain.tif"], [(0, 7)], (48, 64)), (1, 64, 48), "uint16")
    with pytest.raises(NotVirtualizable, match="NeuroConv writes"):
        _imaging_array(_Pages([tmp_path / "plain.tif"], rows, (48, 64)), (4, 64, 48), "float32")


def test_imaging_frames_from_hdf5(tmp_path):
    """roiextractors reads channel 0 of a (channel, frame, rows, columns) dataset, here big-endian."""
    from types import SimpleNamespace

    h5py = pytest.importorskip("h5py")
    x = np.random.default_rng(3).integers(0, 4000, (2, 10, 12, 16)).astype(">u2")
    with h5py.File(tmp_path / "movie.h5", "w") as f:
        f.create_dataset("mov", data=x)
        f.create_dataset("chunked", data=x, chunks=(1, 1, 12, 16))
    extractor = SimpleNamespace(filepath=tmp_path / "movie.h5", _mov_field="mov")
    array = _imaging_array(extractor, (10, 16, 12), ">u2")
    np.testing.assert_array_equal(_read(array), x[0].transpose(0, 2, 1))

    extractor._mov_field = "chunked"
    with pytest.raises(NotVirtualizable, match="chunked"):
        _imaging_array(extractor, (10, 16, 12), ">u2")


EPHYS, OPHYS = "ephys", "ophys"

# ScanImage files are grouped on GIN by the version of the file format
SCANIMAGE = "imaging_datasets/ScanImage/tiff_format_version"

# Each case: the testing dataset, the NeuroConv interface, its arguments (paths are relative to the dataset),
# the dataset that virtualize replaces with its shape (or a list of them), and how many source files the
# references point into. A last, optional entry gives options for the conversion.
CASES = {
    "SpikeGLX AP band": (
        EPHYS,
        "SpikeGLXRecordingInterface",
        {"folder_path": "spikeglx/Noise4Sam_g0", "stream_id": "imec0.ap"},
        ("ElectricalSeriesImec0AP/data", (1155, 384)),
        1,
    ),
    "SpikeGLX NIDQ": (
        EPHYS,
        "SpikeGLXNIDQAnalogInterface",
        {"folder_path": "spikeglx/Noise4Sam_g0"},
        ("TimeSeriesNidqAnalog/data", (60864, 8)),
        1,
    ),
    "Open Ephys binary": (
        EPHYS,
        "OpenEphysBinaryRecordingInterface",
        {
            "folder_path": "openephysbinary/v0.5.3_two_neuropixels_stream/Record_Node_107",
            "stream_name": "Record_Node_107#Neuropix-PXI-116.0",
        },
        ("ElectricalSeries/data", (30000, 384)),
        1,
    ),
    "Open Ephys binary with a sync channel": (
        EPHYS,
        "OpenEphysBinaryRecordingInterface",
        {
            "folder_path": "openephysbinary/v0.6.x_neuropixels_with_sync",
            "stream_name": "Record Node 104#Neuropix-PXI-100.ProbeA-AP",
        },
        ("ElectricalSeries/data", (1000, 384)),
        1,
    ),
    "Neuroscope": (
        EPHYS,
        "NeuroScopeRecordingInterface",
        {"file_path": "neuroscope/test1/test1.dat"},
        ("ElectricalSeries/data", (10, 8)),
        1,
    ),
    "MCS raw": (
        EPHYS,
        "MCSRawRecordingInterface",
        {"file_path": "rawmcs/raw_mcs_with_header_1.raw"},
        ("ElectricalSeries/data", (100000, 60)),
        1,
    ),
    "Blackrock": (
        EPHYS,
        "BlackrockRecordingInterface",
        {"file_path": "blackrock/FileSpec2.3001.ns5"},
        ("ElectricalSeries/data", (900300, 10)),
        1,
    ),
    "Blackrock with a pause": (
        EPHYS,
        "BlackrockRecordingInterface",
        {"file_path": "blackrock/segment/PauseCorrect/pause_correct.ns2"},
        [("ElectricalSeriesSegment0/data", (4000, 16)), ("ElectricalSeriesSegment1/data", (4000, 16))],
        1,
    ),
    "Blackrock with a packet per sample": (
        EPHYS,
        "BlackrockRecordingInterface",
        {"file_path": "blackrock/blackrock_3_0_ptp/20231027-125608-001.ns6"},
        ("ElectricalSeries/data", (64469, 65)),
        1,
    ),
    "SpikeGadgets": (
        EPHYS,
        "SpikeGadgetsRecordingInterface",
        {"file_path": "spikegadgets/20210225_em8_minirec2_ac.rec"},
        ("ElectricalSeries/data", (8000, 512)),
        1,
    ),
    "Intan, blocks after the header": (
        EPHYS,
        "IntanRecordingInterface",
        {"file_path": "intan/intan_rhd_test_1.rhd"},
        ("ElectricalSeries/data", (30000, 192)),
        1,
    ),
    "Intan, one file per signal": (
        EPHYS,
        "IntanRecordingInterface",
        {"file_path": "intan/intan_fps_test_231117_052500/info.rhd"},
        ("ElectricalSeries/data", (24320, 64)),
        1,
    ),
    "Intan, one file per channel": (
        EPHYS,
        "IntanRecordingInterface",
        {"file_path": "intan/intan_fpc_test_231117_052630/info.rhd"},
        ("ElectricalSeries/data", (24320, 64)),
        64,
    ),
    "Open Ephys legacy": (
        EPHYS,
        "OpenEphysLegacyRecordingInterface",
        {"folder_path": "openephys/openephys_rhythmdata_test_nodes/Record Node 120"},
        ("ElectricalSeries/data", (67584, 32)),
        32,
    ),
    "EDF": (
        EPHYS,
        "EDFRecordingInterface",
        {"file_path": "edf/edf+C.edf"},
        ("ElectricalSeries/data", (256, 5)),
        1,
        {"data_representation": "digital_counts"},  # NeuroConv's default for EDF is to store scaled values
    ),
    "MEArec": (
        EPHYS,
        "MEArecRecordingInterface",
        {"file_path": "mearec/mearec_test_10s.h5"},
        ("ElectricalSeries/data", (320000, 32)),
        1,
    ),
    "Biocam": (
        EPHYS,
        "BiocamRecordingInterface",
        {"file_path": "biocam/biocam_hw3.0_fw1.7.0.12_raw.brw"},
        ("ElectricalSeries/data", (5000, 100)),
        1,
    ),
    "WhiteMatter": (
        EPHYS,
        "WhiteMatterRecordingInterface",
        {
            "file_path": "whitematter/HSW_2024_12_12__10_28_23__70min_17sec__hsamp_64ch_25000sps_stub.bin",
            "sampling_frequency": 25000.0,
            "num_channels": 64,
        },
        ("ElectricalSeries/data", (25000, 64)),
        1,
    ),
    "CellExplorer": (
        EPHYS,
        "CellExplorerRecordingInterface",
        {"folder_path": "cellexplorer/dataset_4/Peter_MS22_180629_110319_concat_stubbed"},
        ("ElectricalSeries/data", (1000, 128)),
        1,
    ),
    "TIFF stack": (
        OPHYS,
        "TiffImagingInterface",
        {"file_paths": ["imaging_datasets/Tif/demoMovie.tif"], "sampling_frequency": 30.0},
        ("MicroscopySeries/data", (2000, 80, 60)),
        1,
    ),
    "ScanImage": (
        OPHYS,
        "ScanImageImagingInterface",
        {"file_path": f"{SCANIMAGE}_4/acquisition_setup/planar_single_channel_resonant_version_2020_1/planar.tif"},
        ("TwoPhotonSeries/data", (3, 64, 64)),
        1,
    ),
    "ScanImage, one of two channels": (
        OPHYS,
        "ScanImageImagingInterface",
        {
            "file_path": f"{SCANIMAGE}_3/acquisition_setup/planar_two_channels_resonant_version_2016b/planar.tif",
            "channel_name": "Channel 2",
        },
        ("TwoPhotonSeriesChannel2/data", (10, 64, 64)),
        1,
    ),
    "ScanImage volumes": (
        OPHYS,
        "ScanImageImagingInterface",
        {
            "file_path": f"{SCANIMAGE}_4/time_structure/volumetric_flyback_frames_single_channel_version_2021_0/volume_00002_00001.tif"
        },
        ("TwoPhotonSeries/data", (3, 20, 20, 9)),
        1,
    ),
    "ScanImage volumes, one slice sample of one channel": (
        OPHYS,
        "ScanImageImagingInterface",
        {
            "file_path": f"{SCANIMAGE}_4/time_structure/slow_stack_frames_saved_channels_one_and_four_version_2023_0/stack.tif",
            "channel_name": "Channel 4",
            "slice_sample": 1,
        },
        ("TwoPhotonSeriesChannel4/data", (3, 64, 64, 2)),
        1,
    ),
    "HDF5 movie": (
        OPHYS,
        "Hdf5ImagingInterface",
        {"file_path": "imaging_datasets/hdf5/demoMovie.hdf5"},
        ("MicroscopySeries/data", (2000, 80, 60)),
        1,
    ),
    "Bruker volumes, one file per plane": (
        OPHYS,
        "BrukerTiffImagingInterface",
        {"folder_path": "imaging_datasets/BrukerTif/NCCR32_2022_11_03_IntoTheVoid_t_series-005"},
        ("TwoPhotonSeries/data", (5, 64, 64, 2)),
        10,
    ),
    "Bruker, one plane of two": (
        OPHYS,
        "BrukerTiffImagingInterface",
        {
            "folder_path": "imaging_datasets/BrukerTif/NCCR32_2022_11_03_IntoTheVoid_t_series-005",
            "plane_index": 1,
        },
        ("TwoPhotonSeriesPlane1/data", (5, 64, 64)),
        5,
    ),
    "Thor, three files": (
        OPHYS,
        "ThorImagingInterface",
        {"file_path": "imaging_datasets/ThorlabsTiff/acquisition_setup/planar_single_channel/ChanA_001_001_001_001.tif"},
        ("TwoPhotonSeriesDefault/data", (3, 512, 512)),
        3,
    ),
    "Micro-Manager, two files": (
        OPHYS,
        "MicroManagerTiffImagingInterface",
        {"folder_path": "imaging_datasets/MicroManagerTif/mmstack/micromanager_version_2_0_0/binary_data_layout/split_files"},
        ("MicroscopySeries/data", (20, 64, 64)),
        2,
    ),
}

# Interfaces whose data cannot be referenced: the dataset, the interface, its arguments, and what the error says
REFUSED = {
    # NeuroConv scales EDF samples unless it is asked not to, since each channel may have its own offset
    "EDF, scaled": (EPHYS, "EDFRecordingInterface", {"file_path": "edf/edf+C.edf"}, "digital_counts"),
    # NEO gives this recording a negative gain, because its input was inverted, and SpikeInterface
    # then negates the samples it reads and keeps the gain positive.
    "Neuralynx, inverted input": (
        EPHYS,
        "NeuralynxRecordingInterface",
        {"folder_path": "neuralynx/Cheetah_v5.4.0/original_data"},
        "negates this recording's samples",
    ),
    "Thor, LZW compressed": (
        OPHYS,
        "ThorImagingInterface",
        {
            "file_path": "imaging_datasets/ThorlabsTiff/binary_data_layout/two_channels_three_planes_lzw_compressed/ChanA_0001_0001_0001_0001.tif",
            "channel_name": "ChanA",
        },
        "compressed or stored in several pieces",
    ),
}


def _local_source(dataset, source):
    """An interface's arguments with its paths downloaded and made absolute.

    A file is downloaded with the rest of its folder, since a recording is often several files. In the ephys
    dataset that is the format's whole folder, which the other GIN tests use too.
    """
    from gin_data import fetch, folder

    local = {}
    for key, value in source.items():
        paths = _paths(key, value)
        for path in paths:
            fetch(dataset, _to_download(dataset, key, path))
        absolute = [os.path.join(folder(dataset), path) for path in paths]
        local[key] = value if not paths else absolute if key.endswith("_paths") else absolute[0]
    return local


def _paths(key, value):
    """The paths in one argument of an interface: several for file_paths, and none if it is not a path."""
    if key.endswith("_paths"):
        return value
    return [value] if key.endswith("_path") else []


def _to_download(dataset, key, value):
    """The folder to download for one path argument of an interface."""
    if dataset == EPHYS:
        return value.split("/")[0]
    return value if key == "folder_path" else os.path.dirname(value)


# Everything these tests read from GIN, for gin_data.py to download ahead of them
GIN_PATHS = sorted(
    {
        (dataset, _to_download(dataset, key, path))
        for dataset, source in [(case[0], case[2]) for case in CASES.values()]
        + [(case[0], case[2]) for case in REFUSED.values()]
        for key, value in source.items()
        for path in _paths(key, value)
    }
)


@pytest.mark.gin
@pytest.mark.parametrize("case", CASES)
def test_same_as_neuroconv(case, tmp_path):
    """Every dataset of the virtual file equals the file NeuroConv writes for the same recording."""
    import h5py

    datainterfaces = pytest.importorskip("neuroconv.datainterfaces")
    dataset, interface_name, source, replaced, n_sources, *options = CASES[case]
    options = options[0] if options else {}
    interface = getattr(datainterfaces, interface_name)(**_local_source(dataset, source))
    metadata = interface.get_metadata()
    metadata["NWBFile"].setdefault("session_start_time", datetime(2026, 1, 1, tzinfo=timezone.utc))

    interface.run_conversion(nwbfile_path=str(tmp_path / "copied.nwb"), metadata=metadata, overwrite=True, **options)

    nwbfile = interface.create_nwbfile(metadata=metadata, **options)
    virtual_arrays = virtualize(nwbfile)
    expected = replaced if isinstance(replaced, list) else [replaced]
    assert sorted((name, array.shape) for name, array in virtual_arrays.items()) == expected
    rfs = write_virtual_nwb(nwbfile)
    assert len(rfs["sources"]) == n_sources

    virtual = open_rfs(rfs)
    different, compared = [], 0

    def compare(name, obj):
        nonlocal compared
        if not isinstance(obj, h5py.Dataset) or name.startswith("specifications/"):
            return
        if h5py.check_ref_dtype(obj.dtype) is not None or obj.dtype.kind == "V":
            return  # references and tables of them, which each file encodes its own way
        copied, referenced = obj[()], virtual[name]
        referenced = np.asarray(referenced[...] if referenced.shape else referenced[()])
        if obj.dtype.kind in "iufb":
            same = np.array_equal(copied, referenced, equal_nan=obj.dtype.kind == "f")
        else:
            strings = [v.decode() if isinstance(v, bytes) else str(v) for v in np.atleast_1d(copied).ravel()]
            same = strings == [str(v) for v in np.atleast_1d(referenced).ravel()]
        compared += 1
        if not same:
            different.append(name)

    with h5py.File(tmp_path / "copied.nwb", "r") as copied_file:
        # visit holds h5py's lock, and zarr reads in a thread of its own, which waits for that lock if it
        # happens to free an h5py object. So the files are compared after the visit, not during it.
        names = []
        copied_file.visit(names.append)
        for name in names:
            compare(name, copied_file[name])
    assert different == ["file_create_date"]
    assert compared >= 8  # the fewest datasets of any case, which is the NIDQ recording with no electrodes

    with NWBZarrIO(RfsStore(rfs), mode="r") as io:
        io.read()
        assert pynwb.validate(io=io) == []


@pytest.mark.gin  # needs no testing data, but NeuroConv, which only the job that runs these tests installs
def test_wav_audio_same_as_neuroconv(tmp_path):
    """A WAV file, which NeuroConv maps into memory, as the AcousticWaveformSeries of a virtual file."""
    import h5py

    wavfile = pytest.importorskip("scipy.io.wavfile")
    datainterfaces = pytest.importorskip("neuroconv.datainterfaces")
    samples = np.random.default_rng(15).integers(-3000, 3000, (22050, 2)).astype("<i2")
    wavfile.write(tmp_path / "sound.wav", 44100, samples)
    interface = datainterfaces.AudioInterface(file_path=tmp_path / "sound.wav")
    metadata = interface.get_metadata()
    metadata["NWBFile"].setdefault("session_start_time", datetime(2026, 1, 1, tzinfo=timezone.utc))
    options = {"parent_container": "stimulus"}
    interface.run_conversion(nwbfile_path=str(tmp_path / "copied.nwb"), metadata=metadata, overwrite=True, **options)

    nwbfile = interface.create_nwbfile(metadata=metadata, **options)
    virtual_arrays = virtualize(nwbfile)
    assert [(name, array.shape) for name, array in virtual_arrays.items()] == [("AcousticWaveformSeries/data", (22050, 2))]
    rfs = write_virtual_nwb(nwbfile)
    assert list(rfs["sources"]) == [str(tmp_path / "sound.wav")]
    series = "stimulus/presentation/AcousticWaveformSeries"
    virtual = open_rfs(rfs)
    with h5py.File(tmp_path / "copied.nwb", "r") as copied:
        np.testing.assert_array_equal(virtual[f"{series}/data"][...], copied[f"{series}/data"][()])
        np.testing.assert_array_equal(virtual[f"{series}/data"][...], samples)
        assert virtual[f"{series}/starting_time"][()] == copied[f"{series}/starting_time"][()]
    # pynwb.validate raises for this file and for the one NeuroConv wrote, because of the ndx-sound
    # extension, so the file is only read back here.
    with NWBZarrIO(RfsStore(rfs), mode="r") as io:
        assert io.read().stimulus["AcousticWaveformSeries"].data.shape == (22050, 2)


@pytest.mark.gin
@pytest.mark.parametrize("case", REFUSED)
def test_refused(case):
    """Data that cannot be referenced raises, and with strict off is left for NeuroConv to copy."""
    datainterfaces = pytest.importorskip("neuroconv.datainterfaces")
    dataset, interface_name, source, message = REFUSED[case]
    interface = getattr(datainterfaces, interface_name)(**_local_source(dataset, source))
    metadata = interface.get_metadata()
    metadata["NWBFile"].setdefault("session_start_time", datetime(2026, 1, 1, tzinfo=timezone.utc))
    nwbfile = interface.create_nwbfile(metadata=metadata)
    with pytest.raises(NotVirtualizable, match=message):
        virtualize(nwbfile)
    assert virtualize(nwbfile, strict=False) == {}

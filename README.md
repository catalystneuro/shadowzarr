# shadowzarr

Represent remote HDF5 NWB files as Zarr v3 via JSON reference file systems.

## What it does

shadowzarr reads the metadata and chunk layout of an HDF5 file (local or remote) and produces a small JSON file that describes the same data as a Zarr v3 store. The JSON contains:

- **Zarr v3 metadata** (`zarr.json` entries for every group and array)
- **Chunk references** pointing to byte ranges in the original HDF5 file (`[url, offset, size]`)
- **Inline data** for small datasets (base64-encoded)

When you open this JSON, shadowzarr provides a zarr v3 `Store` that fetches chunks on demand from the remote HDF5 file using HTTP Range requests. No data is copied — the original file is the source of truth.

![A shadowzarr reference file system copies Zarr metadata and small datasets out of the HDF5 file and stores each chunk as a pointer into it](docs/images/store-contents.svg)

The metadata and small datasets are copied into the JSON when it is generated. Each chunk is a `[url, offset, size]` pointer into the original file and is fetched with an HTTP range request when it is read. The strip on the right enlarges the first 0.8 MB of the 103 GB file, where `c/0/0` begins right after 10 KB of HDF5 headers. The rest of the file holds more chunks, with more headers and heaps spread through it.

## How the Packages Fit Together

shadowzarr sits between the libraries that understand source formats and the libraries that read Zarr.

![shadowzarr reads the headers of source files and writes kerchunk references, which zarr-python reads through shadowzarr's store while fetching byte ranges from the source files; materialize turns the references into an ordinary Zarr store; in MATLAB, matzarr indexes MAT files for zarr-matlab](docs/images/ecosystem.svg)

On the writing side, shadowzarr reads only headers, through h5py, tifffile, and NEO, and writes references in the [kerchunk](https://fsspec.github.io/kerchunk/spec.html) JSON format with Zarr v3 keys. For an NWB file, hdmf-zarr and PyNWB write the file's structure, and NeuroConv can supply the file to write, which is experimental. On the reading side, `RfsStore` is a zarr-python store, so anything built on zarr-python reads the references, including hdmf-zarr's `NWBZarrIO`. A version 1 file is plain kerchunk, which fsspec reads too. A version 2 file, which uses `gen` or `indexes`, needs shadowzarr's store. An array whose bytes are interleaved with others in the file uses the `shadowzarr.keep_bytes` codec, which zarr-python finds once shadowzarr is installed.

MATLAB has a parallel path for MAT files. [matzarr](https://github.com/catalystneuro/matzarr) indexes a `.mat` file into Zarr v3 metadata and a `manifest.json`, which the `ManifestStore` of [zarr-matlab](https://github.com/catalystneuro/zarr-matlab) reads, and a script in matzarr translates that index into kerchunk references. zarr-matlab does not read kerchunk references, so the references shadowzarr writes cannot be read from MATLAB as they are.

`materialize` removes the difference. Its output is an ordinary Zarr v3 store with no references, which zarr-python, zarr-matlab, and zarrita.js all read.

## How it relates to Lindi

[Lindi](https://github.com/NeurodataWithoutBorders/lindi) does something similar but targets Zarr v2 and creates an h5py-like shim object for use with `pynwb.NWBHDF5IO`.

shadowzarr instead produces a proper Zarr v3 store, following the [unified convention](https://github.com/NeurodataWithoutBorders/lindi/issues/125) that aligns Lindi and hdmf-zarr. hdmf-zarr adopted this convention in its Zarr v3 release (0.14.0), so a shadowzarr store can be read with `hdmf_zarr.NWBZarrIO` directly, without an h5py shim layer.

## Installation

```bash
pip install shadowzarr
```

shadowzarr needs Python 3.12 or newer. Extras install what each kind of source needs:

| Extra | For |
|---|---|
| `shadowzarr[nwb]` | Writing virtual NWB files, and writing them as HDF5 |
| `shadowzarr[neo]` | Electrophysiology formats that NEO reads |
| `shadowzarr[tiff]` | TIFF files |
| `shadowzarr[virtualizarr]` | Formats that VirtualiZarr parses |
| `shadowzarr[icechunk]` | Icechunk repositories |

To work on shadowzarr itself, clone the repository and run `pip install -e ".[dev]"`.

## Quick start

### Generate a reference file system from a remote NWB file

```python
from shadowzarr import generate_rfs, write_rfs

url = "https://api.dandiarchive.org/api/assets/6e7e9b91-0d66-45af-b646-dfb11e4d9967/download/"

rfs = generate_rfs(url)
write_rfs(rfs, "example.shadowzarr.json")
```

Pass the URL, and shadowzarr reads the file's headers over HTTP. h5py walks the index of a chunked dataset one node at a time, and in a file written in pieces those nodes lie throughout the file, so each would cost a request. shadowzarr reads the nodes of such an index ahead, a level at a time and in parallel, when h5py reaches its root. For a 137 GB file on DANDI whose recording has 196,608 chunks, generating references went from more than 15 minutes to 28 seconds.

### Load the JSON and read data as Zarr v3

```python
from shadowzarr import open_rfs

root = open_rfs("example.shadowzarr.json")

# Browse the hierarchy
print(root.attrs["neurodata_type"])  # 'NWBFile'

# Read data (fetched from remote HDF5 via byte-range requests)
spike_times = root["units/spike_times"][:]
print(spike_times.shape)  # (359781,)
```

### Generate from a local HDF5 file

If you have a local copy but want chunk references to point to a remote URL:

```python
from shadowzarr import generate_rfs, write_rfs

rfs = generate_rfs(
    "https://example.com/data.nwb",
    local_hdf5_path="/path/to/local/data.nwb",
)
write_rfs(rfs, "data.shadowzarr.json")
```

### Read as an NWB file with hdmf-zarr

With hdmf-zarr 0.14.0 or later, pass the store to `NWBZarrIO`:

```python
from hdmf_zarr import NWBZarrIO
from shadowzarr import RfsStore, load_rfs

with NWBZarrIO(RfsStore(load_rfs("example.shadowzarr.json")), mode="r") as io:
    nwbfile = io.read()
    print(nwbfile.acquisition)
```

## Files with many chunks

A long electrophysiology recording can have millions of chunks. Listing each one in the JSON makes a file of hundreds of megabytes that has to be downloaded and parsed before anything can be read. For this reason, `generate_rfs` gives any array with more than `chunk_index_threshold` chunks (default 1000) a chunk index in place of individual refs. The index is a `uint64` array shaped like the chunk grid plus a last axis of length 2, holding `(offset, nbytes)` for each chunk, the same layout as the Zarr v3 sharding index. Chunks that were never written hold `2**64 - 1`.

Write to a path that does not end in `.json` to get a directory:

```python
rfs = generate_rfs(url)
write_rfs(rfs, "example.shadowzarr")
root = open_rfs("example.shadowzarr")  # also accepts a URL to the directory
```

![The same file as a single JSON and as a directory, with the chunk refs of large arrays moved into index arrays](docs/images/json-vs-directory.svg)

This is the DANDI file from the example below in both forms. The 327,680 chunk refs of the `ElectricalSeries` are two thirds of the single JSON, and the whole 48.4 MB is read when it is opened. In the directory, the four arrays with more than 1,000 chunks become index arrays, and opening reads only `refs.json`.

Opening the directory reads only `refs.json`. Each index is itself an ordinary Zarr array, chunked so that one index chunk holds the entries for about 65,536 data chunks and compressed with Blosc (zstd with byte shuffle). An index chunk is read the first time any data chunk it covers is requested, and recent index chunks are kept in memory. Because they are plain Zarr arrays, any Zarr library, including zarrita.js, can read them. For a synthetic NWB file with 2 million chunks, the directory is 0.8 MB against 176 MB for the single JSON, and `NWBZarrIO.read()` takes 0.04 s against 1.5 s.

### The refs.json Format

`refs.json` is a [kerchunk reference file](https://fsspec.github.io/kerchunk/spec.html) with Zarr v3 keys and a few additions. For the file in the example below it looks like this, shortened:

```json
{
  "version": 2,
  "templates": {"u0": "https://api.dandiarchive.org/api/assets/5a9cc6f1-aeaf-46cc-aae7-ea27960236ea/download/"},
  "refs": {
    "zarr.json": "{\"zarr_format\":3,\"node_type\":\"group\",...}",
    "acquisition/ElectricalSeries/data/zarr.json": "{\"shape\":[495184000,160],...}",
    "acquisition/Video: Rat08-20130708-02-run/timestamps/c/0": ["{{u0}}", 73293974410, 3559],
    "session_description/c": "base64:AQAAAK4DAABUaGUgY29uc29saWRhdGlvbi..."
  },
  "indexes": {
    "acquisition/ElectricalSeries/data": {
      "url": "https://api.dandiarchive.org/api/assets/5a9cc6f1-aeaf-46cc-aae7-ea27960236ea/download/",
      "index": "index/acquisition/ElectricalSeries/data"
    }
  },
  "sources": {
    "https://api.dandiarchive.org/api/assets/5a9cc6f1-aeaf-46cc-aae7-ea27960236ea/download/": {
      "size": 102986180753,
      "etag": "\"b885aa8ec05afd3337ae440e35249431-1535\""
    }
  }
}
```

`refs` holds the Zarr metadata, small datasets, and a `[url, offset, size]` entry for each chunk of an array with at most 1,000 chunks. Strings and tables of object references are also held in `refs`, because HDF5 keeps them in heaps that a byte range cannot address, and a chunk of 4 KiB or more held there is compressed with zstd. For each larger array, `indexes` gives the file its chunks are in and the path of its index array, relative to `refs.json`. There is nothing in between: a reader looks up the array in `indexes`, opens that Zarr array, and reads the index chunk it needs. `gen`, the `keep_bytes` codec, and `sources` are described below.

A directory that uses `indexes` or `gen` is marked `"version": 2`, so readers that only know version 1 of the kerchunk format refuse it instead of returning fill values for the chunks they cannot find. Writing to a path ending in `.json` produces a version 1 file with every chunk listed in `refs`, which any kerchunk reader can open.

### Contiguous Datasets

HDF5 stores a dataset that was written without chunking as one contiguous block. As a single Zarr chunk, reading any part of it would fetch all of it. `generate_rfs` presents a contiguous dataset larger than `contiguous_chunk_bytes` (default 4 MiB) as slabs along its first axis, described by one kerchunk `gen` entry such as this one:

```json
{"key": "acquisition/timestamps/c/{{i}}", "url": "{{u0}}", "offset": "{{2048 + i * 4194304}}", "length": "4194304", "dimensions": {"i": {"stop": 58}}}
```

shadowzarr computes a slab's offset when that chunk is requested. The slab height divides the first axis when a divisor is close to the target, so every slab has the same length. When none does, the last slab is read at full length, and zarr discards the part past the end of the array.

### Arrays Stored with Other Bytes

Some files store an array together with bytes that do not belong to it. A SpikeGLX recording holds 384 neural channels and one sync channel, interleaved sample by sample, so no byte range contains the neural channels alone. Other formats put a header in front of every sample. For these, the array's codecs say which bytes of the file belong to it, with the `shadowzarr.keep_bytes` codec right after the `bytes` codec:

```json
"codecs": [
  {"name": "bytes", "configuration": {"endian": "little"}},
  {"name": "shadowzarr.keep_bytes", "configuration": {"record_size": 770, "keep": [[0, 768]]}}
]
```

Every chunk of the array is read as consecutive records of `record_size` bytes, here one sample of all 385 int16 channels. From each record the byte ranges in `keep` are taken and joined in the order listed, and the rest is dropped. The rest of the Zarr metadata describes only the selected data, a 384-column array. Listing several ranges keeps columns that are not next to each other, and listing them in another order reorders the columns. The codec applies to uncompressed data, and since what it drops cannot be restored, it only decodes.

Because the selection is a codec, the references stay plain `[url, offset, size]` byte ranges, so a single `.json` file is version 1 kerchunk and an Icechunk repository holds the chunks as virtual chunks. The codec is registered with zarr-python under the `zarr.codecs` entry point when shadowzarr is installed, so fsspec's reference file system, Icechunk, and anything else built on zarr-python read these arrays without shadowzarr's store. The JavaScript store registers it with zarrita.js. `RfsBuilder.add_selection` adds the codec to an array that is already in the builder:

```python
from shadowzarr import RfsBuilder
from shadowzarr.builder import columns_selection

record_size, keep = columns_selection(n_columns=385, itemsize=2, columns=slice(0, 384))
builder = RfsBuilder()
builder.add_group("")
builder.add_array("imec0.ap", shape=[n_samples, 384], data_type="int16", chunk_shape=[30_000, 384])
builder.add_selection("imec0.ap", record_size, keep)
builder.add_contiguous_chunks(
    "imec0.ap", url=url, start=0, shape=[n_samples, 384], chunk_shape=[30_000, 384], itemsize=2, row_bytes=record_size
)
```

A request for part of a chunk reads only those bytes of the file. For an array with the `keep_bytes` codec, the chunk is the records as the file stores them, so the range is of the records; zarr-python reads whole chunks of such an array.

### Detecting Changed Files

A reference is a URL and a byte range, so it would return wrong data without any error if the file it points into were replaced. `generate_rfs` records each file's size and, for remote files, its ETag under `sources`. For DANDI assets these come from the asset metadata, whose `dandi:dandi-etag` is the ETag S3 reports. When reading, shadowzarr sends `If-Match` with every range request so that the server refuses it if the file has changed, compares the total size the server reports, and checks the size of local files. Any mismatch raises `SourceChangedError`. Pass `validate_sources=False` to `open_rfs` to turn the checks off.

### MATLAB Files

MATLAB `.mat` files saved with `-v7.3` are HDF5 files with a 512-byte userblock in front, and shadowzarr reads them like any other HDF5 file. HDF5 1.14 and later report chunk offsets from the start of the file, but HDF5 1.10 reports them from the end of the userblock, so `generate_rfs` checks one stored block against the file and corrects the offsets if needed. shadowzarr presents the data as HDF5 stores it: arrays are transposed relative to MATLAB, `char` arrays are UTF-16 codes, and cell arrays are references into `#refs#`. [matzarr](https://github.com/catalystneuro/matzarr) reads the same files from MATLAB with MATLAB semantics.

### Example

This file from DANDI has an `ElectricalSeries` of 495,184,000 samples by 160 channels (int16 at 20 kHz, about 6.9 hours). The HDF5 file stores it in chunks of 241,790 samples by 1 channel, about 12 seconds of one channel each, so its chunk grid is 2,048 by 160, or 327,680 data chunks.

```python
rfs = generate_rfs("https://api.dandiarchive.org/api/assets/5a9cc6f1-aeaf-46cc-aae7-ea27960236ea/download/")
write_rfs(rfs, "example.shadowzarr")
```

In the single JSON, those 327,680 data chunks are 327,680 entries in `refs`. In the directory, they are one index array at `index/acquisition/ElectricalSeries/data` with shape (2,048, 160, 2), chunked as (409, 160, 2), so it has 6 index chunks of about 320 KB each after compression. Each index chunk covers 409 rows of the data chunk grid for all 160 channels, which is the first 82 minutes of the recording for index chunk 0, the next 82 minutes for index chunk 1, and so on.

To read one second starting one hour in on channel 17:

```python
root = open_rfs("example.shadowzarr")
data = root["acquisition/ElectricalSeries/data"][72_000_000:72_020_000, 17]
```

![Reading data chunk c/297/17: row 297 falls in index chunk 0, entry [297, 17] gives the byte range, and one range request fetches it](docs/images/index-lookup.svg)

The circled numbers match the steps below. The drawing is not to scale: each of the 2,048 rows of the chunk grid would be a fraction of a pixel, and the last index chunk, which covers only 3 rows, is drawn larger than it is.

1. Samples 72,000,000 to 72,019,999 fall in row 297 of the data chunk grid (297 × 241,790 = 71,811,630), so zarr asks the store for data chunk `acquisition/ElectricalSeries/data/c/297/17`.
2. The chunk is not in `refs`, but the array is in `indexes`, which points to the index array at `index/acquisition/ElectricalSeries/data`. `(297, 17)` is in index chunk `(0, 0, 0)`, since 297 // 409 = 0, so the store reads `index/acquisition/ElectricalSeries/data/c/0/0/0`. This is the only index read, and later reads in the first 82 minutes reuse it from memory.
3. Entry `[297, 17]` of that index chunk gives the byte offset and size of the data chunk in the HDF5 file, and the store fetches those bytes with one HTTP range request.

Reading the same second on all 160 channels needs data chunks `c/297/0` through `c/297/159`, which all sit in the same index chunk, so it still reads one index chunk and then fetches 160 data chunks.

Pass `chunk_index_threshold=None` to `generate_rfs` to list every chunk in `refs` in memory as well.

## TIFF Files

`generate_rfs_tiff` builds references for a TIFF file with [tifffile](https://github.com/cgohlke/tifffile), which handles strips and tiles, multi-page series, and OME and other pyramids. Install it with `pip install shadowzarr[tiff]`.

```python
from shadowzarr import generate_rfs_tiff, open_rfs

root = open_rfs(generate_rfs_tiff("stack.ome.tif"))
frame = root["0"][100]      # series 0; a pyramid has its levels at "0/0", "0/1", ...
```

Series `i` is stored at path `"i"`, the layout bioformats2raw uses for OME-Zarr. The pages of an uncompressed stack are usually evenly spaced in the file, and then the whole series is one `gen` entry. TIFF deflate and zstd chunks are ordinary zlib and zstd streams, so they get the standard `numcodecs.zlib` and `zstd` codecs, which any Zarr library can decode. Other compressions, such as LZW, JPEG, and the horizontal predictor, use the Zarr codecs from imagecodecs, which shadowzarr registers when it opens such a file. Other readers need imagecodecs too, and browser readers do not have them. Strips that do not divide the image evenly are read one page at a time when the pages are uncompressed and stored in one piece.

## Electrophysiology Formats Read by NEO

`generate_rfs_neo` builds references from a [NEO](https://neo.readthedocs.io) raw reader, for the formats whose NEO readers describe where their signals are stored: SpikeGLX, Open Ephys binary, Axon, BrainVision, Elan, Micromed, NeuroNexus, Neuroscope, Multi Channel Systems raw, raw binary, WinEDR, WinWCP, and Maxwell. Install it with `pip install shadowzarr[neo]`.

```python
from neo.rawio import SpikeGLXRawIO
from shadowzarr import generate_rfs_neo, write_rfs

reader = SpikeGLXRawIO(dirname="Noise4Sam_g0")
rfs = generate_rfs_neo(reader, url_for=lambda path: "https://my-bucket/" + path)
write_rfs(rfs, "Noise4Sam_g0.shadowzarr")
```

Each of NEO's signal buffers becomes one array, time by channel, at `"<buffer id>"` for a recording with one segment and at `"block<b>/segment<s>/<buffer id>"` otherwise. The samples of a raw buffer are evenly spaced in the file, so the whole buffer is one `gen` entry however long the recording is. The array's `neo` attribute lists the streams stored in the buffer, with the columns that belong to each, the sampling rate, `t_start`, and each channel's id, name, units, gain, and offset. `url_for` maps the local paths NEO reads to where the files are hosted.

Continuous integration checks the arrays against NEO's own reads on the recordings NEO tests these readers with, which are hosted on [GIN](https://gin.g-node.org/NeuralEnsemble/ephy_testing_data): 59 recordings across 12 of these formats, with every block, segment, and stream equal. Run the same tests locally with `pytest -m gin`, which downloads about 300 MB with datalad. Maxwell recordings are stored in HDF5 with MaxWell's own compression filter, for which there is no Zarr codec, so only uncompressed Maxwell files can be referenced. When a recording ends partway through its last chunk at the end of the file, that chunk is shorter than the others; shadowzarr pads it, but other Zarr readers will not read it.

## Virtual Arrays

A `VirtualArray` describes an array stored in other files: its shape, data type, and chunking, and where its chunks are. It holds no data. It can be sliced and stacked like an array, and the result is another `VirtualArray` that points at the same bytes.

```python
from shadowzarr import RfsBuilder, VirtualArray, stack

raw = VirtualArray.contiguous("run_g0_t0.imec0.ap.bin", shape=[n_samples, 385], dtype="int16")
neural = raw[:, :384]             # drop the sync channel
sync = raw[:, 384]
first_minute = neural[: 60 * 30_000]

# One file per channel becomes a time by channel array
channels = [VirtualArray.contiguous(path, shape=[n_samples], dtype="int16", offset=16384) for path in paths]
signal = stack(channels, axis=1)

builder = RfsBuilder()
builder.add_group("")
neural.add_to(builder, "neural", dimension_names=["time", "channel"])
rfs = builder.build()
```

A slice along the first axis of a contiguous array moves the byte range. A slice or a list of indices along a later axis becomes a `keep_bytes` codec. Any other array can be indexed by whole chunks: any slice or list along an axis with one element per chunk, such as the pages of a TIFF stack (`pages[::2]`), and slices that start and stop on chunk boundaries elsewhere. `VirtualArray.from_chunks` makes an uncompressed array from chunks given one by one, each a file, an offset, and a length. `stack` joins arrays of the same shape, data type, and chunking along a new axis: each keeps its chunks, which get one more coordinate. `transpose` puts the axes in another order, as for a TIFF stack stored (page, row, column) that an NWB `TwoPhotonSeries` wants as (frame, x, y): `pages.transpose(0, 2, 1)`. The chunks stay as the file has them, and the array gets the Zarr `transpose` codec when a chunk's bytes depend on the order, which they do not when the chunk extends along one axis only. zarr-python reads whole chunks from an array with that codec, so it suits small chunks such as one frame. `VirtualArray.from_rfs(rfs, path)` takes an array from a reference file system that a generator built, which can be placed in another file or stacked. Only contiguous arrays can be sliced inside their chunks, and before they are stacked or transposed, because slicing inside the chunks of any other array would need its data. Joining arrays end to end along an existing axis is not supported.

Some formats store a packet for every sample, with a header before the values. `VirtualArray.records` describes those: each row of the array is in one record of fixed size, after `skip` bytes. `VirtualArray.from_memmap` takes a `numpy.memmap`, or a view of one, and returns the part of the file it shows, which is a short way to reference what a reader already maps into memory.

```python
# 13 bytes of header, then 64 int16 samples, in every packet
signal = VirtualArray.records(path, shape=[n_samples, 64], dtype="int16", record_size=141, skip=13, offset=header_size)

packets = np.memmap(path, dtype=[("header", "u1", 13), ("samples", "<i2", 64)], mode="r", offset=header_size)
signal = VirtualArray.from_memmap(packets["samples"])
```

Other formats write a header and then a fixed number of samples, over and over. `VirtualArray.blocks` describes those: each record of the file holds one chunk of the array. Where a record holds each channel's samples together, the block is channels by samples, and transposing the result gives samples by channels.

```python
# Records of 24372 bytes, each holding 60 samples of 192 channels, one channel after another
stored = VirtualArray.blocks(
    path, shape=[192, n_samples], chunk_shape=[192, 60], dtype="uint16", record_size=24372, offset=first_block, axis=1
)
signal = stored.transpose(1, 0)
```

`virtual_arrays_neo(reader)` returns one `VirtualArray` for each signal stream of a NEO reader, holding only that stream's channels, with the stream's sampling rate and channel information in `attributes`. `generate_rfs_neo` describes each buffer as the file stores it. `virtual_arrays_neo` also covers Blackrock, SpikeGadgets, Intan, Neuralynx, Open Ephys in its legacy format, and EDF, whose NEO readers do not describe their buffers. Most of them read through memory maps, which say where the data is. EDF is read through a library, so its layout is taken from the file's header. MEArec and Biocam files are HDF5, so their datasets are referenced as `generate_rfs` would. Intan's digital channels and stimulation current are left out, because NEO computes their values from the stored words. Not referenced: an Open Ephys recording with gaps, which NEO fills with zeros, a discontinuous EDF+ file, BDF files, whose samples are 24 bits, and Biocam files whose values are inverted or that store only events.

Several of these formats store records of a few hundred samples: 60 or 128 for an Intan file with blocks after its header, 512 for Neuralynx, 1024 for Open Ephys, and whatever a data record holds for EDF. Each record becomes one chunk, and for Neuralynx and Open Ephys one chunk per channel, so reading them makes many small requests.

## Virtual NWB Files

`shadowzarr.nwb` writes an NWB file whose large datasets are references to the acquisition files, so that no signal data is read or copied. Build the `NWBFile` with [pynwb](https://pynwb.readthedocs.io) as usual and give each large dataset a `VirtualArray`'s placeholder as its data. Install with `pip install shadowzarr[nwb]`.

```python
from hdmf_zarr import NWBZarrIO
from neo.rawio import SpikeGLXRawIO
from pynwb.ecephys import ElectricalSeries
from shadowzarr import RfsStore, load_rfs, virtual_arrays_neo
from shadowzarr.nwb import write_virtual_nwb

arrays = virtual_arrays_neo(SpikeGLXRawIO(dirname="Noise4Sam_g0"))
ap = arrays["imec0.ap"]           # 384 neural channels of the 385 in the file

nwbfile = ...                     # an NWBFile with a device, an electrode group, and 384 electrodes
nwbfile.add_acquisition(
    ElectricalSeries(
        name="ElectricalSeries",
        data=ap.placeholder(),
        electrodes=nwbfile.create_electrode_table_region(list(range(384)), "all electrodes"),
        rate=ap.attributes["sampling_rate"],
        conversion=1e-6,
        channel_conversion=ap.attributes["gain"],
    )
)
write_virtual_nwb(nwbfile, "session.nwb.shadowzarr")

with NWBZarrIO(RfsStore(load_rfs("session.nwb.shadowzarr")), mode="r") as io:
    nwbfile = io.read()
```

hdmf-zarr writes the file's structure: the groups, attributes, object ids, references, the cached specification, and every dataset that holds real data. For a placeholder it writes only the array's metadata, and `write_virtual_nwb` adds the chunk locations. One file can draw on any number of source files. The result reads through `NWBZarrIO`, passes `pynwb.validate`, and can be exported to an ordinary NWB file with `NWBZarrIO.export` or `NWBHDF5IO.export`, passing `write_args={"link_data": False}` so that the data is copied.

The scaling of a series stays in NWB's `conversion`, `offset`, and `channel_conversion`, so the file's integers are referenced as they are. Continuous integration writes a SpikeGLX recording from GIN this way and compares both series with NEO's reads.

### From NeuroConv

`shadowzarr.neuroconv_bridge.virtualize` takes an NWB file that [NeuroConv](https://neuroconv.readthedocs.io) built in memory and swaps its data iterators for references, so NeuroConv supplies the metadata and the tables, and the signals stay in the source files.

```python
from neuroconv.datainterfaces import SpikeGLXRecordingInterface
from shadowzarr.neuroconv_bridge import virtualize
from shadowzarr.nwb import write_virtual_nwb

interface = SpikeGLXRecordingInterface(folder_path="Noise4Sam_g0", stream_id="imec0.ap")
nwbfile = interface.create_nwbfile(metadata=interface.get_metadata())
virtualize(nwbfile)
write_virtual_nwb(nwbfile, "session.nwb.shadowzarr")
```

For electrophysiology it covers recordings that SpikeInterface reads through a NEO reader that `virtual_arrays_neo` supports, and recordings it reads as plain binary files, as it does WhiteMatter and CellExplorer. An array that is a memory map of a file, which is how NeuroConv reads WAV audio, is referenced too. For imaging it covers roiextractors' TIFF extractors (plain TIFF stacks, ScanImage, Thor, Micro-Manager, and Bruker, planes and volumes), which keep a table of the page that holds each frame, and its HDF5 extractor. Each TIFF page becomes one chunk, and the frames are transposed into the (frame, width, height) order NeuroConv writes. A Neuralynx recording whose input was inverted, which is the usual setting, is refused: NEO gives it a negative gain, and SpikeInterface then negates the samples it reads, so the file NeuroConv writes holds other values than the recording does. EDF needs `data_representation="digital_counts"` in `create_nwbfile`, because NeuroConv scales EDF samples by default; it accepts that option when the channels share one offset. Anything else raises `NotVirtualizable` too: scaled values, compressed TIFF pages, frames cropped out of a page, and readers that do not say where their data is. With `strict=False` those are left for NeuroConv to copy.

Continuous integration compares the result with NeuroConv's own conversion on GIN data, for SpikeGLX (AP band and NIDQ), Open Ephys binary, Neuroscope, MCS raw, Blackrock, SpikeGadgets, Intan, Open Ephys legacy, EDF, MEArec, Biocam, WhiteMatter, CellExplorer, WAV audio, a TIFF stack, ScanImage (single and two channels, planes, and volumes), an HDF5 movie, Bruker, Thor, and Micro-Manager. Every dataset is equal except the file's creation time.

This is experimental. It needs NeuroConv 0.11 or newer, the first release that supports Zarr v3.

## Formats That VirtualiZarr Parses

[VirtualiZarr](https://virtualizarr.readthedocs.io) parses NetCDF, HDF5, GRIB, FITS, Zarr, and kerchunk references into a `ManifestStore`: Zarr metadata and, for each array, a manifest of where its chunks are. `shadowzarr.virtualizarr` takes those manifests. Install with `pip install shadowzarr[virtualizarr]`.

```python
from obspec_utils.registry import ObjectStoreRegistry
from obstore.store import LocalStore
from virtualizarr.parsers import HDFParser
from shadowzarr import write_rfs
from shadowzarr.virtualizarr import manifest_store_to_rfs, virtual_array

store = HDFParser()(url="file:///data/air.nc", registry=ObjectStoreRegistry({"file://": LocalStore()}))
write_rfs(manifest_store_to_rfs(store), "air.shadowzarr")
```

`manifest_store_to_rfs` writes the whole store as a reference file system, with a chunk index for each array that has many chunks. `virtual_array` takes one `ManifestArray` as a `VirtualArray`, to stack, transpose, or put in an NWB file. An uncompressed array stored in one piece of one file becomes a contiguous `VirtualArray`, so it can also be sliced along any axis, which a `ManifestArray` cannot do by column.

For HDF5 files, including NWB files, use `generate_rfs`. It translates links and object references to the attributes hdmf-zarr reads, stores small arrays inline, and splits large contiguous datasets into chunks, none of which `manifest_store_to_rfs` does. By default it reads the file with shadowzarr's own parser. To read it with VirtualiZarr's, pass `parser="virtualizarr"`:

```python
from shadowzarr import generate_rfs

rfs = generate_rfs("session.nwb", parser="virtualizarr")
```

This requires VirtualiZarr 2.9 or later. The result has the same arrays, attributes, and links. There are two limitations:

- A file with an attribute that holds bytes that are not text raises an error, until VirtualiZarr [can store such attributes](https://github.com/zarr-developers/VirtualiZarr/pull/1144).
- A file that has both a userblock, as MATLAB v7.3 files do, and a contiguous dataset with no storage raises an error.

## Icechunk Repositories

[Icechunk](https://icechunk.io) is a transactional store for Zarr v3 that keeps its history as snapshots. Besides the chunks it stores itself, it holds virtual chunks, which are byte ranges of other files, as the references here are. `shadowzarr.icechunk` converts in both directions. Install with `pip install shadowzarr[icechunk]`.

```python
import icechunk
import zarr
from shadowzarr.icechunk import icechunk_to_rfs, rfs_to_icechunk

config = icechunk.RepositoryConfig.default()
config.set_virtual_chunk_container(
    icechunk.VirtualChunkContainer("https://api.dandiarchive.org/", icechunk.http_store())
)
repo = icechunk.Repository.create(
    icechunk.local_filesystem_storage("example.icechunk"),
    config=config,
    authorize_virtual_chunk_access={"https://api.dandiarchive.org/": icechunk.credentials.HttpAccess},
)
session = repo.writable_session("main")
rfs_to_icechunk("example.shadowzarr", session)
session.commit("Add the file")

root = zarr.open_group(repo.readonly_session("main").store, mode="r")
rfs = icechunk_to_rfs(repo.readonly_session("main"))
```

`rfs_to_icechunk` writes the groups, arrays, and attributes as they are. Each `[url, offset, size]` reference, each entry of a chunk index, and each chunk of a `gen` entry becomes a virtual chunk, and what `refs` holds inline is written into the repository. The ETag recorded under `sources` goes with each virtual chunk, so Icechunk refuses to read a file that has changed, as `RfsStore` does. The size recorded for a local file has no counterpart and is not checked. A repository reads virtual chunks only from the places its virtual chunk containers name, so it needs a container for each place the references point into. A local path is written as a `file://` URL, and `url_for` maps a location to another one, such as a DANDI download URL to the `s3://dandiarchive/blobs/...` object behind it.

Icechunk has no counterpart for some of what a reference file system holds. An array with the `keep_bytes` codec keeps it in its metadata and its chunks are virtual like any others, so reading the repository needs shadowzarr installed.

- A last chunk that is shorter than a full chunk, which `RfsStore` pads, is read and written into the repository. That is at most one chunk for each run of contiguous data.
- Icechunk refuses metadata that holds `NaN` or `Infinity` as bare words, which is how zarr-python writes such attributes. They are written as the strings `"NaN"`, `"Infinity"`, and `"-Infinity"` and read back as strings. PyNWB does not accept a string where it expects a number, so an NWB file with such an attribute, for example a `TimeSeries` with `resolution=NaN`, does not read through `NWBZarrIO` after this.
- Consolidated metadata, which hdmf-zarr writes in the root group, is left out. A repository already reads all of its metadata from one snapshot, and a second copy would go stale when the repository changes.

Apart from the attributes above, a virtual NWB file written into a repository reads with `NWBZarrIO(session.store, mode="r")`.

`icechunk_to_rfs` reads the repository with VirtualiZarr's `IcechunkParser`. A virtual chunk becomes a reference to the same byte range, and an array with more than 1,000 chunks in one file gets a chunk index. The chunks the repository stores itself are copied into the references, which suits repositories where those are small, such as strings and coordinates. Pass `native_chunks_prefix`, the location of the repository's `chunks` directory, to reference them where they are instead. `RfsStore` reads local paths and http(s) URLs, so virtual chunks at other locations, such as `s3://`, need `url_for` to map them. A `gen` entry does not come back as one: its chunks return listed in `refs` or in a chunk index.

## Block Statistics

Finding a time window in an irregularly sampled NWB series normally means reading its whole `timestamps` array. `shadowzarr.block_statistics` stores the minimum and maximum of every block of an array next to it, so a reader can bisect that small array and read only the one or two blocks the window falls in. The convention, a draft, is in [docs/block-statistics.md](docs/block-statistics.md).

```python
from shadowzarr import generate_rfs, open_rfs
from shadowzarr.block_statistics import add_block_statistics, find_range

path = "acquisition/probe_729445652_lfp/probe_729445652_lfp_data/timestamps"
rfs = generate_rfs("https://api.dandiarchive.org/api/assets/86db184c-6fad-4005-85cc-98d9a400d39c/download/")
rfs = add_block_statistics(rfs, {path: {"sorted": "ascending"}})  # one block per chunk

root = open_rfs(rfs)
window = find_range(root[path], 1200.0, 1202.0)  # slice of the samples in [1200, 1202] s
```

- `add_block_statistics` reads each listed array once and adds its statistics to the references as inline chunks next to the array, at `.stats/<array name>/minmax/<block shape>` in the same group (for example `.stats/timestamps/minmax/11799`), so `write_rfs` and `rfs_to_icechunk` carry them. The array's `block_statistics` attribute lists them.
- `block_shape` is in elements. Along each dimension it must divide the chunk size, be a multiple of it, or cover the whole dimension. A size of 1 keeps a dimension, so `[30000, 1]` on `(time, channel)` data gives a value per channel per 30,000 samples. `granularity=N` means N chunks per block.
- A list of option sets for one array adds several levels, one array per block shape. The data is read once: a level whose blocks are whole numbers of a finer level's is rolled up from it. `write_block_statistics(array, levels=[...])` does the same in a Zarr store.
- `write_block_statistics` does the same for an array in a writable Zarr store, and `load_block_statistics` returns an array's statistics.
- `searchsorted(array, values, side)` gives what `np.searchsorted` gives. `values` may be a scalar or an array in any order. It bisects the coarsest level, then reads only the parts of finer levels and of the data that the values fall in, each block once. `find_range(array, low, high)` is the slice between two of them.
- `minmax_range(array, start, stop)` gives the exact minimum and maximum of `array[start:stop]` along the first dimension, per channel with blocks of `[n, 1]`. It uses whole coarse blocks inside the range, finer levels toward the edges, and reads the data only for the partial blocks at the two ends.
- Both bisect only arrays marked `sorted: "ascending"`. Without statistics they read the whole array.

On the Allen Visual Coding LFP timestamps above (12.1 million values, 97 MB in 1,024 chunks), finding a 2 s window took 0.13 s, 3 requests and 0.14 MB, against 7.4 s, 1,024 requests and 63 MB to read the whole array. The statistics are 16 KB and took 7 s to compute. `scripts/block_statistics_benchmark.py` measures this for any file and also compares the 1 s index temporaldata uses.

`scripts/block_statistics_minmax_benchmark.py` measures `minmax_range` against reading a window on a remote recording. On the Allen LFP (89 channels, 4.3 GB), a 30 min window took 1.1 s, 180 requests and 17 MB, against 28 s, 4,361 requests and 419 MB to read it. `scripts/block_statistics_levels_benchmark.py` measures what levels add, on a rechunked copy with simulated storage latency.

hdmf-zarr reads every group, so `NWBZarrIO` warns once for each array under `.stats`; the file otherwise reads as before.

Only `minmax` is defined so far.

## Materializing

`materialize` reads the bytes a reference file system points at and writes them into an ordinary Zarr store, which then no longer depends on the source files.

```python
from shadowzarr import materialize

report = materialize("session.nwb.shadowzarr", "session.nwb.zarr")
```

Groups, attributes, and datasets stored in the references file are copied as they are. Each array whose chunks are references is rewritten: by default an array of numbers is cut into chunks of about 4 MiB along its first axis and compressed with zarr's default compressor, and any other array is copied as stored. A `layout` function chooses per array, returning arguments for `zarr.create_array` or `None` to leave the array's chunks as they are:

```python
from zarr.codecs import BloscCodec

def layout(path, array):
    if path.endswith("ElectricalSeries/data"):
        return {"chunks": (30_000, 64), "compressors": BloscCodec(cname="zstd", clevel=5, shuffle="shuffle")}
    return {}

materialize("session.nwb.shadowzarr", "session.nwb.zarr", layout=layout)
```

A virtual NWB file materializes into an NWB Zarr file that `NWBZarrIO` opens from its directory. The reading goes through `RfsStore`, so materializing needs none of the libraries that read the source formats, and it can run wherever the references and the source files can be reached. The returned report gives each rewritten array's size and stored size. Pass `verify=True` to read back what was written and compare.

### To HDF5

A virtual NWB file can also be written as an ordinary NWB file in HDF5. A path that ends in `.nwb`, `.h5`, or `.hdf5` chooses this, and `format="hdf5"` or `format="zarr"` overrides the choice:

```python
materialize("session.nwb.shadowzarr", "session.nwb")
```

PyNWB writes the file's structure, and the referenced arrays are then copied with a bounded amount of memory. By default they are cut into the same chunks as for Zarr and compressed with shuffle and gzip. A `layout` function returns arguments for PyNWB's `H5DataIO` (`chunks`, `compression`, `compression_opts`, `shuffle`), or `None` to store the array in one piece, uncompressed. This needs `pynwb` and `hdmf-zarr` (`pip install shadowzarr[nwb]`), and it does not write reference file systems that are not NWB files.

An existing file is never replaced, because it could be one the references point at. If writing fails, the unfinished file is removed.

## Reading in JavaScript

`js/` holds a [zarrita.js](https://github.com/manzt/zarrita.js) store that reads these reference files in a browser or in Node, including chunk indexes, `gen` entries, and the `keep_bytes` codec. Its tests read files that the Python package writes and compare every array with what Python reads. See [js/README.md](js/README.md). It is not on npm yet.

```ts
import * as zarr from "zarrita";
import { ReferenceStore } from "shadowzarr";

const store = await ReferenceStore.fromUrl("https://example.org/session.nwb.shadowzarr");
const array = await zarr.open.v3(zarr.root(store).resolve("acquisition/ElectricalSeries/data"), { kind: "array" });
const first = await zarr.get(array, [zarr.slice(0, 30000), null]);
```

## Other File Formats

`generate_rfs` is the generator for HDF5. Everything after it (the store, the directory format, chunk indexes, `gen`, and source checks) works for any format, and a generator for another format builds the same references with `RfsBuilder`. For a raw binary recording with 16 interleaved `int16` channels after a 12-byte header:

```python
from shadowzarr import RfsBuilder, open_rfs, write_rfs

builder = RfsBuilder()
builder.add_group("")
builder.add_array("data", shape=[10_000, 16], data_type="int16", chunk_shape=[1000, 16])
builder.add_strided_chunks("data", ndim=2, url="raw.bin", start=12, stride=32_000, length=32_000, count=10)
rfs = builder.build()
write_rfs(rfs, "raw.shadowzarr")
```

`add_chunk` adds one chunk at a time, `add_index` adds all the chunks of a large array as an index array, `add_strided_chunks` adds evenly spaced chunks as a `gen` entry, and `add_inline_chunk` stores small data in the references themselves.

## DANDI support

shadowzarr handles DANDI API URLs automatically. The DANDI URL (which returns a 302 redirect to a presigned S3 URL) is resolved transparently, with the presigned URL cached for 10 minutes.

For embargoed datasets, set the appropriate environment variable:

```bash
export DANDI_API_KEY=your_token_here
# or for sandbox:
export DANDI_SANDBOX_API_KEY=your_token_here
```

## Unified convention

The generated JSON follows the [unified Zarr v3 convention](https://github.com/hdmf-dev/hdmf-zarr/issues/335) for representing HDF5/NWB concepts in Zarr:

| Feature | Convention |
|---------|-----------|
| Groups | `zarr.json` with `node_type: "group"` |
| Arrays | `zarr.json` with `node_type: "array"`, codecs pipeline |
| Scalars | Zero-dimensional array: `shape: []`, `chunk_shape: []`, single chunk keyed `c` |
| Dataset dtype | `_DTYPE` attribute on non-compound arrays: the numpy type name (e.g. `"float64"`), `"str"` for strings, `"object_reference"` for references |
| Soft links | `_LINKS` list on parent group: `[{"name", "source", "path"}]` |
| References in datasets | `_DTYPE: "object_reference"` with target paths as strings; compound reference fields listed in `_REFERENCE_FIELDS` |
| Spec location | Root `.specloc` attribute holds the plain path `"specifications"` |
| Cached specifications | Scalar strings. HDMF before 2.0 wrote each as an array of one string, which is stored here as a scalar so that hdmf-zarr reads it |
| References in attrs | `{"_REFERENCE": {"source": ".", "path": "/target"}}` |
| NaN/Inf in attrs | Written as the strings `"NaN"`, `"Infinity"`, `"-Infinity"`, following the [Non-Finite Attributes convention](https://github.com/hdmf-dev/zarr-non-finite-attributes). See [Attributes That Are Not Finite Numbers](#attributes-that-are-not-finite-numbers) |
| Bytes in attrs | Byte strings that are not valid UTF-8, and HDF5 opaque values, written as `"base64:..."` following the [Bytes Attributes convention](https://github.com/hdmf-dev/zarr-bytes-attributes). See [Attributes That Are Bytes](#attributes-that-are-bytes) |
| Strings | `data_type: "string"` with `vlen-utf8` codec |

## Attributes That Are Not Finite Numbers

JSON has no representation for `NaN`, `Infinity`, or `-Infinity`. Python writes them as bare tokens, which zarr-python reads and most other Zarr implementations refuse, so that a group or array with one such attribute cannot be opened by zarrita.js or stored in Icechunk. Reference file systems store these attributes following the [Non-Finite Attributes Zarr convention](https://github.com/hdmf-dev/zarr-non-finite-attributes):

- A number that is not finite is written as the string `"NaN"`, `"Infinity"`, or `"-Infinity"`, the forms Zarr v3 defines for fill values.
- A string with the same characters is written with the prefix `_str_`, so that a float stays distinct from a string holding the same text.
- A group or array whose attributes are stored this way registers the convention in its `zarr_conventions` attribute. A node with no such number is written as it always was.

Every generator does this, because `RfsBuilder.build` encodes the metadata it holds. zarr-python returns attributes as they are stored, and `decode_attributes` turns them back:

```python
from shadowzarr import decode_attributes, open_rfs

root = open_rfs("example.shadowzarr")
attributes = decode_attributes(root["acquisition/ElectricalSeries/data"].attrs)
```

hdmf-zarr decodes them itself from the version that implements the convention (https://github.com/hdmf-dev/hdmf-zarr/pull/408), so an NWB file read through `NWBZarrIO` needs nothing more. Earlier versions of hdmf-zarr read these attributes as strings. Reference files written before this change hold the bare tokens and still read in Python.

## Attributes That Are Bytes

JSON has no representation for bytes. An HDF5 attribute that holds text is written as a string, as before. A byte string that is not valid UTF-8, such as text in another encoding, and HDF5 opaque data, such as a digest, used to be dropped. They are now stored following the [Bytes Attributes Zarr convention](https://github.com/hdmf-dev/zarr-bytes-attributes), a companion to Non-Finite Attributes:

- Bytes are written as the string `"base64:"` followed by the bytes in base64.
- A string that begins with `base64:` is written with the prefix `_str_`, so that it stays distinct from bytes.
- A group or array whose attributes are stored this way registers the convention in its `zarr_conventions` attribute. A node with no bytes is written as it always was.

`decode_attributes` decodes both conventions, in either order, so the example above returns bytes as `bytes`.

## Local chunk caching

By default, every array slice triggers an HTTP Range request. For repeated access to the same data (common in interactive analysis), you can enable a persistent local cache backed by SQLite:

```python
from shadowzarr import LocalCache, open_rfs

cache = LocalCache()  # persists to ~/.shadowzarr/cache
root = open_rfs("example.shadowzarr.json", local_cache=cache)

# First read fetches from remote; subsequent reads are served from disk
data = root["units/spike_times"][:]
```

To prevent unbounded cache growth, set a size limit. Least-recently-accessed chunks are evicted when the limit is exceeded:

```python
cache = LocalCache(max_size_bytes=500_000_000)  # 500 MB cap
```

## Request merging

zarr asks for the chunks of a selection at the same time. `RfsStore` fetches small chunks of a remote file that are close together in one request, so a recording stored in records of a few kilobytes does not cost a request for each record.

Three parameters control it:

- `merge_gap`: chunks are merged when the gap between them is at most this many bytes (default 32 KiB)
- `max_merge_size`: the most bytes one merged request asks for (default 1 MiB); 0 turns merging off
- `merge_below`: only chunks of at most this many bytes are merged (default 64 KiB)

```python
root = open_rfs("example.shadowzarr.json", merge_gap=100_000, max_merge_size=4 * 2**20)
```

zarr reads at most 10 chunks at a time by default, which is also the most that can share a request. For files with small chunks, raise the limit:

```python
zarr.config.set({"async.concurrency": 100})
```

Larger chunks are left alone because merging them is slower. These are timings of two reads from a file on DANDI (medians of three, October 2026). The small chunks are 2 kB each, laid out like the records of an Open Ephys file. The large ones are the compressed chunks of an LFP recording.

| Read | `async.concurrency` | Merging | Requests | Time |
|---|---|---|---|---|
| 300 chunks of 2 kB | 10 | off | 300 | 1.93 s |
| | 10 | on | 30 | 1.93 s |
| | 100 | off | 300 | 1.41 s |
| | 100 | on | 3 | 0.37 s |
| 82 chunks of 100 kB | 10 | off or on | 82 | 0.6 to 0.7 s |
| | 100 | off or on | 82 | 1.6 to 1.8 s |

With every chunk of the LFP read merged into requests of up to 1 MiB, an earlier version took 1.7 s where separate requests took 1.4 s, which is why `merge_below` exists.

## Architecture

```
shadowzarr/
├── builder.py               # RfsBuilder and write_rfs, independent of the source format
├── hdf5.py                  # HDF5 → reference file system, through RfsBuilder
├── tiff.py                  # TIFF → reference file system, through tifffile and RfsBuilder
├── neo_rawio.py             # NEO raw readers → reference file system, through RfsBuilder
├── virtual.py               # VirtualArray: slicing and stacking arrays stored in other files
├── nwb.py                   # Virtual NWB files, written through hdmf-zarr
├── neuroconv_bridge.py      # NeuroConv's in-memory NWB files → virtual NWB files
├── virtualizarr.py          # VirtualiZarr manifests → reference file system and VirtualArray
├── icechunk.py              # Reference file system ↔ Icechunk repository
├── materialize.py           # Reference file system → ordinary Zarr store or NWB HDF5 file
├── open_rfs.py              # Open RFS as zarr.Group
├── rfs_store.py             # Zarr v3 Store backed by reference file system
├── chunk_index.py           # Byte-range indexes for arrays with many chunks
├── gen.py                   # Lazy evaluation of kerchunk gen entries
├── sources.py               # Recording source files and detecting changes
├── http_store.py            # Read-only zarr Store over HTTP, for remote index arrays
├── remfile.py               # File-like HTTP reader optimized for h5py
├── h5_filters_to_codecs.py  # HDF5 filters → Zarr v3 codec pipeline
├── h5_chunk_utils.py        # HDF5 chunk byte range utilities
├── attr_conversion.py       # HDF5 attrs → JSON-serializable values
├── non_finite.py            # NaN and infinite attributes, stored as valid JSON
├── bytes_attributes.py      # Bytes attributes, stored as base64 strings
├── encoded_attributes.py    # decode_attributes, for both attribute conventions
└── url_resolver.py          # DANDI URL resolution with caching
```

**Data flow:**

```
Remote HDF5 file
    ↓ (h5py + Remfile: read metadata and chunk layout)
Reference file system (.shadowzarr.json, or .shadowzarr/ directory with chunk indexes)
    ↓ (RfsStore: zarr v3 Store implementation)
zarr.Group (read-only, chunks fetched on demand)
    ↓ (hdmf_zarr.NWBZarrIO)
pynwb NWBFile
```

## Public API

These names are meant for other packages to use:

- everything that `shadowzarr` itself exports, listed in `shadowzarr.__all__`;
- `VirtualArray`: the constructors `contiguous`, `records`, `blocks`, `from_memmap`, `from_chunks`, and `from_rfs`; slicing; `transpose`, `add_to`, and `placeholder`; and the attributes `shape`, `dtype`, `ndim`, and `attributes`;
- `shadowzarr.virtual.memmap_location`, which finds the file and offset behind a memory-mapped array;
- `shadowzarr.nwb.write_virtual_nwb`;
- `shadowzarr.neuroconv_bridge.virtualize` and `NotVirtualizable`, which are experimental and may move to NeuroConv.

Anything else may change in any release. While the version is below 1.0, a change that breaks a public name comes with a new minor version (0.1 to 0.2), and the release notes describe the change.

## Releasing

1. Set `version` in `pyproject.toml` and merge the change.
2. Publish a [GitHub release](https://github.com/catalystneuro/shadowzarr/releases/new) whose tag is `v` and that version, such as `v0.1.0`. The `publish.yml` workflow then builds the package and uploads it to PyPI.

## Current limitations

This is v0.1 — the following are not yet implemented:

- Nested compound dtypes (structs within structs)
- Cross-file object references (same-file references are supported)
- External array links (`_EXTERNAL_ARRAY_LINK`)

## Acknowledgments

shadowzarr builds on two earlier projects:

- [lindi](https://github.com/NeurodataWithoutBorders/lindi), by Jeremy Magland, Ryan Ly, Oliver Ruebel, and contributors, showed how to read remote HDF5 files as Zarr through reference file systems. The reference store, the remote file reader, the URL resolver, and the conversion of HDF5 attributes, chunks, and filters started as ports of its code.
- [kerchunk](https://github.com/fsspec/kerchunk), from the fsspec project, introduced the reference format that shadowzarr writes and extends. The conversion of HDF5 chunks and filters came to lindi from kerchunk.

## License

shadowzarr is available under the [BSD 3-Clause License](LICENSE). The licenses of lindi and kerchunk are in [THIRD_PARTY_NOTICES](THIRD_PARTY_NOTICES).

# YuvLut: a study of 3D LUTs that work directly on YUV

Can a `.cube` LUT be applied to 4:2:0 and 4:2:2 video without the detour through RGB, and is that better?
This repository holds the answer: a working AviSynth+ plugin, the programs that measured it, and what we learned.

![Cube() on the left, YuvLut() on the right](docs/f1_frame8895.png)

*Frame 8895 of a UHD HLG broadcast (4:2:2), HLG to BT.709. Left: `Cube()` in 16 bit RGB. Right: `YuvLut()`.
A hard frame on purpose: in the very saturated red and cyan the vectorscope shows small differences.*

## Goal

LUT files are defined in RGB, video is YUV with less chroma than luma. The usual way is 4:2:0 -> 4:4:4 -> RGB -> LUT -> YUV -> 4:2:0:
three values for every pixel, and chroma that is scaled up and down again. We wanted a LUT that

- reads the normal RGB `.cube` files, here the collection of FranceBB's [LinearTransformation](https://github.com/FranceBB/LinearTransformation),
- computes luma per luma pixel and chroma per chroma pixel,
- is faster than the way through RGB, and not worse.

## Result

| UHD 10 bit, 1 thread | |
|---|---|
| **YuvLut**, 4:2:0, in AviSynth+ | **60 fps** |
| `Cube()` (vscube) with avsresize, same frame | 21 fps |
| `Cube()` with AviSynth's own conversions, same frame | 19 fps |

Intel Core Ultra 9 285K, PQ to BT.709, time of the source and the host subtracted.

Accuracy, against the LUT on real 4:4:4 pictures, 8 LUTs, HLG, PQ and SDR sources:

- **Chroma:** 4 to 11 dB better than RGB with bilinear chroma scaling in 4:2:0, 1 to 8 dB in 4:2:2. Against RGB with Lanczos scaling
  (4:2:0, 6 LUTs) better in 5 of 6. HLG to PQ is the exception: there RGB is up to 2 dB better.
- **Luma:** mostly within 1 dB of RGB, at worst 1.6 dB behind RGB with Lanczos.
- As a pure function, without subsampling, an RGB LUT of 33 points stays closer to the original. YuvLut wins because it does not resample chroma.

## How it works

When the script loads, the `.cube` is turned into tables for this one combination of matrices, in about 0.1 s:

    Y'  = curve(Y)               + correction(Y, U, V)    per luma pixel, with interpolated chroma positions
    UV' = curve(Y) + matrix * UV + correction(Y, U, V)    per chroma pixel, with the averaged luma around it

The curves are the LUT on the grey axis, so greys stay exact. The corrections are two small 3D grids, 17 (Y) x 49 x 49 (U, V).

## Obstacles

| Obstacle | Solution |
|---|---|
| Only about a quarter of the YUV cube is valid RGB, a plain YUV LUT wastes most of its points and was clearly worse | Grid points move to where the LUT bends, one of them exactly on neutral |
| Values read from the `.cube` at the grid points leave large errors between them | Least-squares fit to 1.5 million sampled colours, weighted towards valid ones |
| The first grid (33 x 17 x 17) was blurry in colour | Measuring showed that chroma needs the resolution, not luma: 17 x 49 x 49 |
| Without RGB it was not faster at all: both ways took the same time in float | 16 bit integers, 8 cell corners in one 16 byte load, chroma positions interpolated instead of looked up |
| The RGB way cannot serve as the truth, it blurs chroma itself | UHD scaled down to 1080p gives real 4:4:4 to compare with |
| Our RGB baseline scaled chroma bilinearly, which flattered the new method | Repeated with bicubic and Lanczos: the lead shrinks, and is lost for HLG to PQ |
| Two luma samples per chroma pixel and a chroma matrix per brightness looked good on paper | Hardly any or mixed gain when measured, removed from the fast path |

## Open

- Dark saturated colours are off by about 1 of 1023 steps in chroma; single pixels in extreme colours by much more (41 in one frame).
- LUTs with hard edges, such as keying one colour, are not tested and will suit it less.
- No GPU version, no 4:4:4, no full range, no 1D `.cube` files.

## Use

Download `YuvLut.dll` from the [releases](https://github.com/emcodem/avisynth_yuvlut_study/releases): one file, Windows 64 bit, nothing else to install.

    LoadPlugin("...\YuvLut.dll")
    YuvLut("PQ_to_BT709_v1.cube", matrix_out="709")

`YuvLut(clip, string cube, string matrix_out, string matrix_in, string siting, int bits, int ny=17, int nc=49, int threads=1, bool precise=false)`

- Input: planar 4:2:0 or 4:2:2, 8 to 16 bit, limited range. `bits`: depth of the output, default as the input.
- `matrix_out` ("709", "2020", "601") is required, a `.cube` file does not say what it gives out.
- `matrix_in` and `siting` ("left", "topleft") come from `_Matrix` and `_ChromaLocation` if not given; 4:2:2 is always left.
- `_Matrix` is set, `_Transfer` and `_Primaries` are removed: set them yourself.
- Threads: `Prefetch(n)`. `precise=true` is the slower float path. The CPU needs AVX2 and FMA3.

## Build and measure

Windows, Visual Studio Build Tools with CMake: `build.cmd [path of vcvars64.bat]`. The measuring programs need Python with NumPy, and ffmpeg.

    git clone https://github.com/FranceBB/LinearTransformation third_party/LinearTransformation
    python tools/make_frames.py hlg_clip1 video.mxf 20 90 150      # also with pq_... and sdr_..., from UHD videos

- `tools/e2e.py` 4:2:0 and 4:2:2 against real 4:4:4, `tools/fair.py HLG_to_PQ ...` against better RGB scaling, `tools/speed.py`
- `tools/approx.py` only the function, `tools/sweep.py` grids and weights
- `tests/test_plugin.py` checks the plugin, `tests/bench_avs.py` times it against `Cube()`; both read `tests/local.txt`
- `samples/compare_cube_yuvlut.avs` makes the picture above, for AvsPmod; also with a flip and a difference view. It reads `samples/local.avsi`

The test videos and the LUTs are not part of this repository.

## Licence

GPL-3.0, see [LICENSE](LICENSE). `third_party/avisynth` holds the headers of [AviSynth+](https://github.com/AviSynth/AviSynthPlus) under their own licence.

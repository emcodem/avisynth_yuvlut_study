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

## How to avoid clipping

Illegal here means: converted back to RGB, a pixel lies outside 0..1. Something later in the chain then clips it.

**It is not a limit of YUV LUTs.** Legal RGB is a tilted box inside the YUV cube. A mixture of points inside a box stays inside, so a YUV LUT
with legal grid points gives only legal colours, as an RGB LUT does. YuvLut can leave the box because it adds curve, matrix and
correction instead of mixing finished colours, and because luma and chroma have separate grids.

**With 4:2:0 and 4:2:2 no LUT alone can promise it.** Pixels with different luma share one chroma sample, so scaling chroma down and up again
makes new illegal pixels. The RGB way has them too, and so do the sources. In 4:2:2 this happens only between pixels side by side, in 4:4:4 not at all.

**How all of them react to extreme values** (pure colours, illegal input, hard edges, EBU R 103, EBU test chart, pictures) is a study of its own:
[open the study](https://emcodem.github.io/avisynth_yuvlut_study/extreme_values/).

We tried three ways, at 10 bit with 8 LUTs:

| | Illegal by > 1 %, 4:4:4, PQ to 709 | Illegal by > 1 %, real 4:2:0 | Luma / chroma PSNR against YuvLut | ms per UHD frame |
|---|---|---|---|---|
| RGB way, bilinear chroma | 0 | 0.038 % | +0.3 / -7.7 dB | 39 |
| YuvLut as it is | 2.9 % | 0.048 % | 0 / 0 | 14.6 |
| 1a. Limiter, chroma only (`limit=1`) | not measured | 0.048 % | 0 / 0 | 18.6 |
| 1b. Limiter, strict, towards grey | not measured | 0 | -2.6 / 0 | 22 |
| **1c. Limiter, strict, clip in RGB (`limit=2`)** | not measured | **0** | -2.6 / 0 | 22 |
| 2a. Plain YUV LUT, 65 x 65 x 65 | 0 | 0.042 % | -1.0 / -0.4 | 15.9 |
| 2b. The same, fitted, grid points clipped to legal RGB | 0 | 0.047 % | -3.5 / +0.2 | 16.2 |
| 3. Penalty for illegal results in the fit | 0.3 % | 0.047 % | 0 / -0.3 | 14.4 |
| RGB way + strict limiter | not measured | 0 | -1.8 / -7.7 | 46 |

4:4:4: one million random legal colours, no subsampling. Real: 13 frames, chroma scaled up bilinearly, mean of the 8 LUTs;
HLG to BT.709 is the worst by far with 0.26 %. Speed: 1 thread, filter only, without AviSynth.

1. **The limiter** works on the finished picture. First it desaturates chroma samples that are illegal with the average luma around them: after that the
   chroma samples keep the same rule as those of the RGB way. Variant 1c gives them the chroma of the colour clipped in RGB instead, which adds no
   colour error on very saturated colours (1b: up to 43 % instead of 26 % of the range). The strict mode then moves the luma of the pixels that are still illegal, and only those.
   This is the only way that reached zero, also with the saturation raised 1.8 times. The price is 7 ms, and luma is further from the LUT (HLG to PQ: -8.5 dB).
   Seen on a screen, which clips illegal pixels itself, the loss on real frames is only 0.1 dB.
   It holds for a player that scales chroma bilinearly; other scalers can overshoot again.
2. **The plain LUT** is legal by design in 4:4:4 and only 9 % slower than YuvLut, but in 4:2:0 it hardly helps. Fitting it improves chroma and costs luma,
   up to -12.7 dB for PQ to BT.2020 SDR; with only 17 x 49 x 49 points and no curve luma loses 10 dB on average.
3. **The penalty** costs no time per frame, only 0.2 s more when loading. It removes most of the LUT's own overshoot, not that of the subsampling.

**Conclusion:** in 4:2:0 the subsampling makes most of the illegal pixels, not the LUT. So a better LUT is not enough: for delivery use `limit=2`,
or a legalizer after the filter, as with the RGB way. For 4:4:4 a plain 65 x 65 x 65 YUV LUT would be the simple answer.
The defaults of the plugin did not change. Ways 2 and 3 exist only in the measuring library, see `tools/legal.py`.

## Very saturated colours

Some LUTs have cliffs: PQ to BT.709 takes red from 0 to 98 % within 2 to 3 % of the input, just before white. YuvLut blends between its grid points, so
the colours beside a cliff are wrong, by up to 26 % of the range (99.9 % of the colours at the edge of legal RGB are better). HLG to BT.709: 6 %, PQ to HLG: 9 %,
the other LUTs below 2 %. Bigger grids hardly help. For the same reason a neutral LUT moves the pure primaries by 5 of 1023 codes.

**`exact=8` repairs it.** When the filter starts, it compares each cell of its tables with the `.cube`. Pixels in cells that are more than 8 codes (of 1023) off
are computed from the `.cube` itself, at the same place and with the same chroma. The cells around them fade between both, so that gradients stay smooth.
The largest error of all 8 LUTs is then 1 %, with `exact=4` 0.6 %, at the edge of legal RGB.

- Use it for LUTs with cliffs: PQ to BT.709, PQ to HLG, HLG to BT.709. The others are within 2 % without it.
- Cost at 1 thread, UHD 4:2:0, for these three LUTs: 16 to 29 ms per frame with `exact=8`, 24 to 37 ms with `exact=4`, about 15 without. The RGB way needs 38.
  Loading takes 0.01 s longer.
- The real frames we have do not come near the cliffs: with PQ to BT.709 the largest error there is 0.7 % without `exact`.
- `exact` does not make edges in 4:2:0 legal. That is the job of `limit=2`, both work together.

Pictures, and every obstacle on the way in detail: [open the study](https://emcodem.github.io/avisynth_yuvlut_study/extreme_values/).

## Open

- `exact` is off by default. Without it very saturated colours can be wrong, see [Very saturated colours](#very-saturated-colours).
- Dark saturated colours are off by about 1 of 1023 steps in chroma; single pixels in extreme colours by much more (41 in one frame).
- LUTs with hard edges, such as keying one colour, are not tested and will suit it less.
- No GPU version, no 4:4:4, no full range, no 1D `.cube` files.

## Use

Download `YuvLut.dll` from the [releases](https://github.com/emcodem/avisynth_yuvlut_study/releases): one file, Windows 64 bit, nothing else to install.

    LoadPlugin("...\YuvLut.dll")
    YuvLut("PQ_to_BT709_v1.cube", matrix_out="709")

`YuvLut(clip, string cube, string matrix_out, string matrix_in, string siting, int bits, int ny=17, int nc=49, int threads=1, bool precise=false, int limit=0, float exact=0)`

- Input: planar 4:2:0 or 4:2:2, 8 to 16 bit, limited range. `bits`: depth of the output, default as the input.
- `matrix_out` ("709", "2020", "601") is required, a `.cube` file does not say what it gives out.
- `matrix_in` and `siting` ("left", "topleft") come from `_Matrix` and `_ChromaLocation` if not given; 4:2:2 is always left.
- `exact`: 0 = off. 8 = colours that the tables get wrong by more than 8 codes (of 1023) are computed from the `.cube`, see [Very saturated colours](#very-saturated-colours). Since v0.2.0.
- `limit`: 1 = chroma is legal RGB at its position, 2 = every pixel is legal RGB, see [How to avoid clipping](#how-to-avoid-clipping). Since v0.2.0.
- `_Matrix` is set, `_Transfer` and `_Primaries` are removed: set them yourself.
- Threads: `Prefetch(n)`. `precise=true` is the slower float path. The CPU needs AVX2 and FMA3.

## Build and measure

Windows, Visual Studio Build Tools with CMake: `build.cmd [path of vcvars64.bat]`. The measuring programs need Python with NumPy, and ffmpeg.

    git clone https://github.com/FranceBB/LinearTransformation third_party/LinearTransformation
    python tools/make_frames.py hlg_clip1 video.mxf 20 90 150      # also with pq_... and sdr_..., from UHD videos

- `tools/e2e.py` 4:2:0 and 4:2:2 against real 4:4:4, `tools/fair.py HLG_to_PQ ...` against better RGB scaling, `tools/speed.py`
- `tools/approx.py` only the function, `tools/sweep.py` grids and weights
- `tools/legal.py` illegal colours and the ways to avoid them, `tools/legal.py speed`, `tools/legal.py sweep PQ_to_709`
- `tools/extreme.py`, `identity_chart.py`, `extreme_pictures.py`, `extreme_why.py`, `exact_cost.py`, `extreme_gradients.py`, `extreme_formats.py`, `extreme_cie.py`, `extreme_page.py` the study of extreme values
- `tests/test_plugin.py` checks the plugin, `tests/bench_avs.py` times it against `Cube()`; both read `tests/local.txt`
- `samples/compare_cube_yuvlut.avs` makes the picture above, for AvsPmod; also with a flip and a difference view. It reads `samples/local.avsi`

The test videos and the LUTs are not part of this repository.

## Licence

GPL-3.0, see [LICENSE](LICENSE). `third_party/avisynth` holds the headers of [AviSynth+](https://github.com/AviSynth/AviSynthPlus) under their own licence.

<p align="center">
  <img src="assets/logo.webp" alt="betterass logo" width="320">
</p>

# betterass

An ASS/SSA subtitle renderer written from scratch. It has libass's API and can stand in for it, but parsing, layout and drawing are new code built for heavy typesetting.

Experimental. Output is meant to look the same as libass, not to match it bit for bit.

- Layout, strokes and drawing run on several threads
- Shapes, blur, clips and shadows can be drawn on the GPU with compute shaders, through libplacebo
- Videos made entirely of subtitle pixels (every pixel its own drawing) are decoded straight into pictures

## Building

Needs meson, FreeType, HarfBuzz, FriBidi and zlib. Fontconfig, libunibreak, iconv and libplacebo are used when found.

System fonts come from DirectWrite on Windows, CoreText on macOS and iOS, the font matcher on Android 10+, and Fontconfig elsewhere.

```
meson setup build
ninja -C build
```

## Using it instead of libass

To rebuild a program against betterass, install it and link `libbetterass`. The header is still `ass/ass.h`.

To replace libass without rebuilding anything, build it under libass's name:

```
meson setup build-libass -Dlibass-name=true
ninja -C build-libass
LD_LIBRARY_PATH=$PWD/build-libass your-player
```

This is for ELF systems (Linux, BSD), and for programs that load libass as a shared library. Programs with libass built in have to be rebuilt.

In the mpv fork this comes from, it is a build switch:

```
meson setup build -Dass-renderer=betterass
```

mpv then draws subtitles on the GPU with `--vo=gpu-next`. `--sub-ass-gpu=no` keeps everything on the CPU, `yes` always uses the GPU, and `auto` (the default) moves back to the CPU while the GPU is too busy.

`--sub-ass-fast=yes` (`ass_set_fast` in the API) draws moving text from saved copies of its letters. It is off by default because moving text can look slightly different.

## Benchmarks

Milliseconds per frame, average / 99th percentile, lower is better. A frame at 24 fps has 41.7 ms.

| Script | libass 0.17.5 | betterass, CPU | betterass, GPU: CPU time |
| --- | --- | --- | --- |
| FSF, 1080p | 12.91 / 22.3 | 2.00 / 3.7 | 2.03 / 4.5 |
| Apothecary Diaries, 1080p | 22.35 / 37.6 | 1.81 / 3.3 | 1.80 / 3.8 |
| Kaguya, 1080p | 6.79 / 24.4 | 1.06 / 3.9 | 0.48 / 3.9 |
| Kaguya, 4K | 18.87 / 72.6 | 1.99 / 7.8 | 0.50 / 4.2 |

The last column is what the CPU spends when the GPU draws. Waiting for the GPU to finish as well, the averages are 2.26, 1.99, 1.43 and 1.95 ms.

On a single thread betterass averages 5.92, 5.68, 3.06 and 5.48 ms.

Peak memory over 30 to 45 seconds of a heavy scene, script and fonts included. GPU memory is not counted.

| Script | libass 0.17.5 | betterass, CPU | betterass, GPU |
| --- | --- | --- | --- |
| FSF, 1080p | 258 MB | 135 MB | 113 MB |
| Apothecary Diaries, 1080p | 213 MB | 82 MB | 85 MB |
| Kaguya, 4K | 471 MB | 242 MB | 82 MB |

Measured on an i7-13620H and an RTX 4060 laptop GPU, with turbo boost off (2.4 GHz). betterass uses 4 threads here, libass renders on one.

The Pop Team Epic release where every pixel of the 1080p video is a subtitle plays in real time, with no late subtitle frames, at about 0.8 of a CPU core for the subtitles.

## Drawing on the GPU

A player has to opt in, because the masks end up in a texture instead of in memory:

1. `ass_set_scenes(renderer, 1)`, then call `ass_render_frame` as usual
2. Take the frame with `ass_get_scene`
3. Pass it to `ass_gpu_draw` (`ass/ass_gpu.h`) for an atlas texture and where each part sits in it
4. Draw the parts from `ass_scene_parts` in order, each with its color

It needs a libplacebo GPU with compute shaders and GLSL 4.30, or OpenGL ES 3.1. On ES, stock libplacebo keeps compute shaders and storage buffers off, so it needs [this patch](https://github.com/KhooLy/mpv/blob/integrated/third_party/libplacebo-gles-compute.patch), and the atlas stops at 4096x4096, which very heavy 4K scenes outgrow. When `ass_gpu_create` or `ass_gpu_draw` fails, turn scenes off and use the `ASS_Image` list.

## License

ISC. The public headers come from libass.

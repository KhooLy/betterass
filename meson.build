project('betterass', 'c', version: '0.1.0', license: 'ISC',
        default_options: ['c_std=gnu11', 'buildtype=release', 'warning_level=2'])

cc = meson.get_compiler('c')
deps = [
    cc.find_library('m', required: false),
    dependency('threads'),
    dependency('freetype2'),
    dependency('harfbuzz'),
    dependency('fribidi', version: '>=1.0'),
    dependency('zlib'),
]
flags = ['-D_GNU_SOURCE', '-Wno-missing-field-initializers']

fontconfig = dependency('fontconfig', required: false)
if fontconfig.found()
    deps += fontconfig
    flags += '-DBA_FONTCONFIG'
endif
unibreak = dependency('libunibreak', required: false)
if unibreak.found()
    deps += unibreak
    flags += '-DBA_UNIBREAK'
endif
iconv = dependency('iconv', required: false)
if iconv.found()
    deps += iconv
    flags += '-DBA_ICONV'
endif

gpu_src = []
placebo = dependency('libplacebo', version: '>=7', required: false)
if placebo.found()
    deps += placebo
    gpu_src = files('src/gpu.c')
endif

inc = include_directories('include', 'include/ass')
betterass = library('betterass',
    'src/eval.c', 'src/font.c', 'src/layout.c', 'src/library.c', 'src/map.c', 'src/mask.c',
    'src/mosaic.c', 'src/num.c', 'src/outline.c', 'src/path.c', 'src/pool.c', 'src/program.c', 'src/raster.c',
    'src/render.c', 'src/sheet.c', 'src/sketch.c', 'src/track.c', gpu_src,
    include_directories: [inc, include_directories('src')],
    dependencies: deps, c_args: flags, install: true)
gpu = placebo.found()
betterass_dep = declare_dependency(include_directories: inc, link_with: betterass)
if gpu
    install_headers('include/ass/ass_gpu.h', subdir: 'ass')
endif

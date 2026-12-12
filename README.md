# ShapeTrail

Real-time tracker for a moving fading transparent shape.

A standalone C++20 image-sequence analysis library. The caller supplies BGR
images, source timestamps, and optional pixel-exclusion masks. The library
returns observed positions, bounding boxes, tracking state, and diagnostics.
It contains no capture pipeline, UI, cursor control, input injection, networking,
or application-specific integration. Repository code is limited to the
algorithm, build configuration, and algorithm tests.

## Visual example

![Recorded ShapeTrail tracking: a cat silhouette fades into rotating texture and moves across a kitchen background](docs/media/shapetrail-demo.gif)

Recorded from a separate local Qt visualizer using a generated photographic
background and a cat silhouette. After a brief visible cue, the silhouette
blends into the background texture, rotates, and moves across the full canvas.
The resulting motion-defined form is easier to distinguish while moving.

Green markers indicate observed points inside the true silhouette; red markers
indicate points outside it. The counters show inside, outside, and missing
observations from left to right. Ground truth is used only to score results,
never as tracker input. Tracking errors and missing observations remain visible.

The GIF preserves recorded playback timing at 10 FPS, with a one-second final
hold; the on-screen clock shows source-sequence time. This is a visual example,
not a performance or accuracy benchmark. Only this recording is included here;
the visualizer source, executables, source images, and recording tools are not
part of this repository. Qt is not a library dependency.

## Algorithm scope

ShapeTrail initializes from a visible white geometric entity, then combines
contour matching, optical flow, particle motion estimates, and recurring
background evidence as that entity fades or becomes transparent. Circular,
square, and irregular contours have dedicated observation paths. It is not a
universal object detector: initialization, contrast, occlusion, and background
conditions affect reliability. A predicted position is not a new observation.

“Real-time” describes incremental frame processing, not a guaranteed frame rate.
Throughput depends on image dimensions, CPU, build settings, and scene content.
There is no claim of perfect tracking or verified containment in every frame.

## Dependencies and build

Requires CMake 3.25+, C++20, and OpenCV 4 modules `core`, `imgproc`, `video`,
`calib3d`, and `photo`. No Python runtime is required.

```sh
cmake -S . -B build -DOpenCV_DIR=<directory-containing-OpenCVConfig.cmake> \
  -DCMAKE_INSTALL_PREFIX=<installation-directory>
cmake --build build --config Release
ctest --test-dir build -C Release --output-on-failure
cmake --install build --config Release
```

On Windows, add `-G "Visual Studio 17 2022" -A x64` if needed. If a Windows
OpenCV world package's configuration requires an unavailable CUDA SDK, use
`-DSHAPETRAIL_OPENCV_WORLD_ROOT=<OpenCV-directory-with-include-and-x64>` instead
of `OpenCV_DIR`. That directory must contain exactly one release
`opencv_world*.lib` version. This option uses that dependency directly; it does
not include an OpenCV distribution.

Static libraries are the default. `-DBUILD_SHARED_LIBS=ON` produces a shared
library, including a DLL and import library on Windows. The caller must use a
compatible compiler, C++ ABI, runtime, and OpenCV version. This is a C++ API,
not a stable C ABI. Make OpenCV's runtime libraries available when running;
shared builds additionally require the ShapeTrail runtime library.

Use `-DSHAPETRAIL_BUILD_TESTS=OFF` to build only the library. Tests use generated
pixel arrays and geometry; no external image collection is included. When
included as a subdirectory, tests are disabled by default.

## Link and call

For an installed package:

```cmake
find_package(ShapeTrail 1 CONFIG REQUIRED)
target_link_libraries(my_target PRIVATE ShapeTrail::shapetrail)
```

Pass `-DCMAKE_PREFIX_PATH=<installation-directory>` plus the OpenCV discovery
option when configuring the consuming project. Alternatively, use
`add_subdirectory(<source-directory>)` and link the same target. A parent that
has already discovered OpenCV may set `SHAPETRAIL_OPENCV_TARGET` to its existing
OpenCV target before adding the subdirectory.

```cpp
#include <shapetrail/tracker.hpp>

shapetrail::Tracker tracker({0, 0, width, height});
// Keep one instance for each image sequence.
auto result = tracker.process(bgrFrame, sourceTimeSeconds);
if (result.observed()) {
    cv::Point2f position = *result.point;
    // Consume this measurement in the caller's own application.
}
```

The library does not select a source, load files, read a wall clock, schedule
frames, or act on the returned position.

## Input and coordinate contract

- Images are `CV_8UC3` in BGR order. Non-contiguous `cv::Mat` storage is supported.
  The ROI must be contained in each input image and be at least 64 by 64 pixels.
  Inputs are not modified or retained by reference.
- Original-image coordinates have a top-left origin, x to the right, and y
  downward, in pixels. `point` and `box` are returned in those coordinates.
- Internally, the image ROI is resized with `cv::INTER_AREA` by
  `min(1, 480 / roi.width)`. Width and height use nearest-even rounding under
  the default floating-point rounding mode. `processingSize()` returns the
  actual internal dimensions. Diagnostic `GateEvidence` uses this internal
  canvas, so it must be transformed before drawing on the input image.
- With the default `initialCenterLock=true`, the initial white entity's center
  must be within 35–65% of canvas width and 40–60% of canvas height; geometric
  background models are enabled. `false` uses wider initialization and the
  general motion path. These are different analysis modes.
- `FrameMasks` contains independent `observation`, `background`, and
  `initialization` masks. They respectively exclude pixels from candidate
  observations, background modeling, and white-entity observations. An empty
  mask excludes nothing. A nonempty mask must be `CV_8UC1` at `processingSize()`;
  nonzero values are normalized as exclusion. Masks do not add positive evidence
  and do not inherit one another implicitly.
- To construct masks, use the same ROI, processing size, and `cv::INTER_AREA`
  resize as the analysis canvas. Do not supply full-frame or screen-space masks.
  No overlay-color thresholds or external-object rules are built into the API.
- Source time is finite, nonnegative seconds. Repeated or decreasing timestamps,
  or gaps greater than one second, enter the recovery path instead of being
  counted as continuous new measurements. Call `reset()` for a new sequence,
  source, or coordinate system.

## State and execution model

Possible states are `SEARCHING`, `LOCKED`, `TRACKING`, `PREDICTED`, `LOST`,
`OCCLUDED`, and `RECOVERING`. `observed()` is true only for a current
`LOCKED`/`TRACKING` measurement. A `PREDICTED` result may have a position but is
not a new measurement. Confidence, support, residual error, and gate evidence
are diagnostics, not decisions about an external workflow.

An unobservable image breaks motion continuity even when its timestamp is
close to the last frame. A locked tracker retains the template and trusted
position, drops pending candidates, and reports no position or box. Recovery
requires two consistent measurements of the same kind at distinct source
times within 250 ms. A second interruption clears the first measurement.
Marking every pixel as unknown in all three masks also breaks continuity.
The tracker rebuilds velocity using only the two observations after the break.

After an interruption the tracker can compare an observed contour with
individual, previously measured views of a recurring texture. It excludes
masked areas and uncertain prior occupancy. A strong competing explanation
prevents publication. When no comparable view exists, the regular contour
and motion paths still use the same recovery and displacement checks.

An instance is stateful and must not be called concurrently. Use independent
instances for independent sequences. The library creates no threads and does
not change OpenCV's thread count or global random seed. Particle sampling uses
fixed, independent instance state; OpenCV's own environment remains controlled
by the caller when reproducibility is needed.

The optional `checkpoint` callback runs synchronously between expensive steps.
Exceptions propagate. Cancellation may occur after internal state has advanced;
call `reset()` or create a new instance before continuing. There are no
background tasks, asynchronous callbacks, or implicit retries.

Only `tracker.hpp` and generated `export.hpp` are installed as public headers.
Background models and numerical sampling are private implementation details.

## License

Project code is available under the [MIT License](LICENSE), using the
[standard MIT text](https://opensource.org/license/mit). Numerical constants
adapted from NumPy retain the [NumPy BSD-3-Clause notice](third_party/numpy-LICENSE).
OpenCV is an external dependency with its own license.

### Intended-use disclaimer

This repository is for computer-vision research and education only.
It provides generic tracking algorithms; do not use it to
bypass the security verification, anti-bot checks, or access controls of any
software or online service.

This statement describes intended use; it does not replace the licenses above
or provide a legal guarantee for a particular use.

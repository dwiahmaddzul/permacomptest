# PermaCompTest

**Can this (old) phone still run AI?** A WebAssembly benchmark that runs entirely
in the browser and maps which local AI tasks a device can handle: object
detection, tracking, body pose, segmentation, sound and bioacoustics,
lightweight sensor AI, small language models and a vision-language model, plus
the raw CPU, memory and thermal numbers behind them. The result opens with a
device grade, a level on a ladder of real jobs, and a Tune mode finds the
thread count and input sizes that suit the device. A separate page,
[/optimize](https://permacomptest.dwiahmad.com/optimize/), measures FP32 and
int8 versions of the detection and sound models on the device and lets the
live features use the better one. Live tests read the real
camera, motion sensors, GPS and microphone, each only after a plain-language
consent step.

Live: **https://permacomptest.dwiahmad.com**

Permacomputing asks us to keep hardware in use for as long as possible and to
choose software that fits the machines we already have. Before turning a retired
phone into a camera trap, a field-notes assistant or an acoustic sensor, it helps
to know what it can actually compute. PermaCompTest answers that in a few minutes,
with no install, no account and no server-side processing.

> Bahasa Indonesia: PermaCompTest menguji langsung di peramban apakah sebuah HP
> (terutama HP lama) masih sanggup menjalankan AI secara lokal: deteksi objek,
> tracking, pose, segmentasi, pengenalan suara dan bioakustik, AI ringan untuk
> sensor, LLM dan VLM kecil, serta kemampuan CPU, memori, dan ketahanan panasnya.
> Uji langsung memakai kamera, sensor gerak, dan GPS sungguhan, selalu dengan
> penjelasan izin lebih dulu. Hasilnya dibuka dengan nilai perangkat (tingkat 1
> sampai 7 pada tangga pekerjaan nyata), lalu peta kemampuan: tugas mana yang
> sanggup, terbatas, atau tidak praktis. Mode Setel mencari jumlah thread dan
> ukuran input terbaik untuk HP itu sendiri, dan halaman Optimalkan model
> (/optimize) membandingkan versi FP32 dan int8 modelnya di HP itu. Semua berjalan
> di perangkat, tidak ada data yang dikirim ke server. Antarmuka tersedia dalam
> Bahasa Indonesia dan English.

## Four modes

| Mode | Tests | Download | Time on a mid-range phone |
|---|---|---|---|
| **Lite** (Hemat) | CPU, soundscape indices, sensor AI: nothing that needs a model | none beyond the page | under a minute |
| **Quick** (Cepat) | CPU, image classification, object detection, sound (EfficientAT mn04), soundscape indices, sensor AI, short repetitions | about 25 MB, once | about a minute |
| **Pro** | everything automatic: adds YOLO11n, body pose, segmentation, the larger sound model, a language model (plus a WebGPU run where available), the vision-language model, 60 s of heat endurance and Tune, with full repetitions | about 500 MB, once | several minutes plus downloads |
| **Tune** (Setel) | CPU, Tune, sound (EfficientAT mn04), soundscape indices, sensor AI: finds the best settings for this device and grades it | about 16 MB, once | about a minute |

Download sizes are what actually travels: GitHub Pages serves the runtimes and
models gzip-compressed (the 14.8 MB ONNX Runtime wasm arrives as 3.9 MB).

Any test can also be ticked on or off by hand. Downloads are cached, so a second
run starts at once. Heat endurance always runs last, so the heat it builds up does
not slow the other tests.

## What it measures

| Test | What runs | Reported |
|---|---|---|
| Device profile | Browser APIs only | cores, approximate RAM, WebAssembly features (SIMD, relaxed SIMD, threads, JSPI), WebGPU adapter, GPU name, storage quota, battery |
| CPU compute | Hand-written C kernels compiled to three WebAssembly builds (scalar, SIMD128, relaxed SIMD with FMA) | f32 GEMM GFLOPS and int8 dot-product GOPS on 1 thread and on all threads, per-thread spread (big.LITTLE), memory read/copy bandwidth, largest reservable wasm memory |
| Image classification | YOLO26n-cls (ImageNet, 224 px) on ONNX Runtime Web, WebAssembly backend | median and p90 latency, end-to-end time, top-5 on a test photo |
| Object detection | YOLO26n (and optionally YOLO11n) at 320 and 640 px | median and p90 latency, FPS, detections drawn on a test photo |
| Body pose | YOLO26n-pose at 320 and 640 px, 17 COCO keypoints | latency, FPS, skeletons drawn on the test photo |
| Segmentation | YOLO26n-seg at 320 and 640 px | latency, FPS, instance masks drawn on the test photo |
| Sound and bioacoustics | [EfficientAT](https://github.com/fschmid56/EfficientAT) MobileNetV3 taggers (mn04, optionally mn10), 527 AudioSet classes, log-mel front-end inside the ONNX graph | time for a 10 s clip and real-time factor, time for a 1 s window and the CPU duty cycle of nonstop listening, top-5 and ecological classes (birds, insects, frogs, chainsaw, gunshot, rain) on a synthetic dawn chorus, and an optional 5 s microphone try-out |
| Language model | llama.cpp via [wllama](https://github.com/ngxson/wllama): SmolLM2 135M, LFM2 350M, Qwen2.5 0.5B, LFM2.5 1.2B, or any GGUF URL | prompt processing (pp) and generation (tg) speed in tokens/s, timed by llama.cpp itself, optional WebGPU run, a sample answer |
| Image to text (VLM, beta) | SmolVLM 256M Instruct (Q8_0 model + projector) via wllama | total time to describe the test photo, image and prompt reading time, writing speed, the answer |
| Soundscape indices | ACI (Pieretti et al. 2011) and NDSI (Kasten et al. 2012) in plain JavaScript with the soundecology defaults: no model, no download | time and CPU duty per 10 s of sound, values for a synthetic dawn chorus and an engine hum |
| Lightweight sensor AI | "Traditional" AI on synthetic sensor data, no permission needed: 38 hand-made features per 2.56 s accelerometer window at 50 Hz (as in UCI HAR), a random forest (20 trees) trained in the page, peak-based step counting, a constant-velocity Kalman filter and Douglas-Peucker simplification for GPS tracks | time per window for features, prediction and step counting, CPU duty of nonstop 50 Hz monitoring, training time, GPS points per second |
| Heat endurance | All-core GEMM for 30, 60 or 180 s | throughput per second, early peak vs. held performance, battery drop |

## Live tests

These run on demand, outside the automatic run, because they need the visitor
to hold the phone, point the camera, go outdoors or type. Each one first shows a
"before you start" panel that says which permission the browser will ask for
(or, for the chat, what will be downloaded), how long the test takes and what
is kept; the browser's own prompt only appears after **Allow and start**.

| Live test | What it does | Kept |
|---|---|---|
| Camera detection and tracking | YOLO26n at 320 px on live camera frames, plus an IoU tracker with a constant-velocity guess that gives each object an ID (the idea behind SORT) | end-to-end FPS, inference and loop time, number of IDs |
| Motion sensors | 10 s of accelerometer and gyroscope events: hold still, then walk | sample rate, interval jitter, noise floor (quietest second), gyroscope present, steps counted |
| Location (GPS) | Waits up to 40 s for the first fix, then watches for 15 s | time to first fix, accuracy (first, best, median), update rate, median drift between fixes |
| Listening station (field mode) | Runs until stopped: every 10 s to 5 min it listens for 5 s, computes ACI and NDSI and, if chosen, runs EfficientAT; keeps the screen awake and logs gaps when the browser pauses the page. Below 30% battery the interval doubles, below 15% it is at least 5 min and indices only. A black screen (double-tap to leave) saves power on OLED screens; its small note moves so nothing burns in | per-line index values, top sound label, battery level, interval and saver level; session summary with battery drain per hour; CSV export. No audio is stored |
| Chat with a language model | Suggests the largest model that still writes about 5 tokens/s here (from a measured model scaled by file size, or roughly from memory bandwidth, and only if it fits in memory), then a plain chat with llama.cpp (wllama) on the CPU, streamed as it writes; works with models that have no chat template too | tokens per second and time until the answer starts, per answer and as a median. What is typed and answered is not stored or sent. It also counts for grade level 6 |
| Microcontroller board (beta) | Reads JSON result lines over Web Serial from a board running compatible firmware ([protocol](docs/MCU.md)); the page never writes firmware | board info, benchmark values, model latency and memory, mean power and energy per inference from a current sensor |

Camera frames, motion samples and coordinates stay in memory while a test runs
and are dropped after it; reports and share links carry only the numbers in the
last column. The microphone try-out in the sound results uses the same consent
step.

## Device grade

The results open with a grade: how far up a ladder of real jobs the device gets.

| Level | Job | Reached when |
|---|---|---|
| 1 | Data logger | WebAssembly runs |
| 2 | Listener without a model | soundscape indices use at most 50% CPU and sensor AI at most 10% |
| 3 | Listener with a model | EfficientAT uses at most 50% CPU when listening nonstop |
| 4 | Periodic camera | one YOLO26n detection at 320 px at least every 2 s |
| 5 | Live camera | tracking at about 8 FPS (from detection), or 10 FPS from the live camera |
| 6 | Language assistant | the tested language model writes at least 4 tokens/s |
| 7 | Image to text | the vision-language model describes a photo within 45 s |

The grade is the last level reached without a gap. A level that failed caps the
grade. A short run cannot judge the higher levels, so the grade counts only what
was tested: Lite mode shows "2/2, level 2 of 2 tested", not a low score out of
7, and says that the rest was not tested. *Continue the grading* then runs only
the missing tests and adds them to the same results: one button up to level 5
(a small download) and one up to level 7 (language and vision-language models,
a few hundred MB), so the data cost is a choice. Strengths above the cap are
listed separately, so one weak spot does not hide them. Detection is judged at the best settings Tune found, so an
old phone is not marked down for a thread count that does not suit it. The grade
also shows the CPU compute (f32 GFLOPS, all cores) and memory bandwidth for
comparing devices.

## Tune (Setel): the best settings for this device

The page normally guesses how many threads to use from the number of cores.
On phones with big and little cores that guess is often wrong. Tune measures
instead:

1. **Thread scaling, two ways**, with the hand-written kernels for every thread
   count from 1 to N. *Free*: each worker loops on its own, like separate jobs.
   *Synchronised*: workers split each step and wait for each other at a
   barrier (Atomics on a SharedArrayBuffer), the way one model's operators run
   in ONNX Runtime or llama.cpp. Every step lasts as long as the slowest core,
   so on big.LITTLE phones the synchronised curve peaks well below N.
2. **ONNX Runtime with the real model.** YOLO26n at 320 px with the usual
   guess, the peak of each curve, all cores and at least one smaller count,
   each in its own worker (ONNX Runtime fixes its thread count at start-up).
   The fastest count is checked a second time; the page only moves away from
   the usual guess for a gain of at least 5%.
3. **Input sizes** 256, 320, 416, 512 and 640 px at the best count. On a slow
   device, sizes above 320 px are estimated from the operation count once a
   frame takes longer than 1.5 s.

The recipe then gives threads for ONNX Runtime (measured) and for llama.cpp
(estimated from the synchronised curve), the largest input size for live
tracking (12 FPS before the camera overhead), for counting (3 FPS) and for a
camera trap (up to 3 s per photo), fewer threads for jobs that run for hours if
the heat test showed throttling, and station settings. *Apply* keeps the recipe
in this browser: the next tests, the live camera and the listening station use
it (the ONNX Runtime thread count from the next page load). *Download profile*
saves a `permacomptest-profile/1` JSON with the settings and the numbers behind
them, for your own apps or firmware.

## Optimise the model (/optimize)

Tune changes how a model runs. `/optimize` changes the model itself: it offers
an int8 version of the two models the live features use, measures both
versions on the device, and suggests one per model.

| Model | FP32 | int8 | Server test on held-out data |
|---|---|---|---|
| YOLO26n (live camera) | 10.8 MB (8.7 MB download) | 4.3 MB (2.6 MB download) | mAP50-95 0.400 to 0.395 at 320 px, 0.478 to 0.471 at 640 px (coco128 images 65 to 128); int8 boxes match FP32 boxes with F1 0.94 at 320 px |
| EfficientAT mn04 (listening station) | 4.3 MB (3.7 MB download) | 2.4 MB (1.7 MB download) | same top class as FP32 in 97 of 100 ESC-50 clips (fold 5), top-5 overlap 0.93 |

`scripts/quantize_models.py` makes them with ONNX Runtime static quantization
(QDQ, int8 weights per channel, uint8 activations, ranges from calibration data
at the 99.999th percentile) and writes `models/variants.json` with the numbers
above. Only layers that tolerate it are quantized. In YOLO26n that is every
convolution and matrix product except the first convolution and the detection
head, calibrated at 320 px, the live camera size. In EfficientAT mn04 it is the
1x1 convolutions and the classifier: quantizing the depthwise and
squeeze-excitation layers as well changed the top class in about 1 clip in 8
and ran slower in WebAssembly. Several variants were compared on the held-out
data before choosing these.

Whether int8 is faster depends on the processor and the browser. In headless
Chrome on a 2-vCPU cloud machine, YOLO26n int8 took 62 ms against 84 ms with one
thread, but both took about 45 ms with two; the int8 sound model was not
faster. So the page measures instead of assuming:

1. **Time** on the same input for both versions, in blocks of three runs with
   the order flipped every round (so heat and background load hit both alike),
   at the input size the live camera uses and on the station's 5 s window, with
   the thread count from Tune if it was applied.
2. **Agreement with FP32 on this device**: detections on four views of the test
   photo (F1, same class and IoU of at least 0.5) and the top classes for six
   synthetic sounds. This catches a browser whose int8 kernels misbehave; the
   accuracy on labelled data is the server test above.
3. **Suggestion**: int8 when it is at least 10% faster on the median, wins at
   least two rounds out of three and still agrees with FP32 (boxes: F1 of at
   least 0.8; sounds: the same top class on at least 5 of 6 and, on average,
   3 of the top 5 shared). On a phone with 2 GB of RAM or less, int8 also wins
   when it is about as fast, for the smaller file and memory. Otherwise FP32
   stays.

*Use this choice* saves the versions in this browser (next to the Tune
settings, without touching them): the live camera and the listening station
then load the chosen file, and their results say so. The main test keeps
FP32, so grades stay comparable between devices. *Download results* saves a
`permacomptest-optimize/1` JSON with the timings, the agreement per input and
the server numbers.

## A second life

After the capability map the page suggests up to three roles that suit the
device (listening station, people or vehicle counter, periodic camera trap,
motion and location logger, field-notes assistant, mini server) and always a
data logger and relay, since almost every device has a place. It also lists
what the device should *not* be used for, in the spirit of the permacomputing
principle "Not Doing": use what is enough, not the heaviest thing that runs.

## Capability map

The results open with a capability map grouped into basics, computer vision,
sound and language. Every task gets one of four states: capable, limited, not
practical, or not tested, with a sentence that says what the number means in the
field (for example "listening nonstop uses 0.6% of CPU time, which suits a
solar-powered field recorder").

Object tracking is not run as a separate model: tracking-by-detection costs one
detection per frame plus a few milliseconds of association, so its row is
derived from the detection speed and labelled as an estimate. Pose and
segmentation are estimated the same way (by operation count) when only detection
was run. The estimates section also scales the measured results to larger
models: vision by operation count, LLMs by file size, because token generation
is limited by memory bandwidth.

| Task | Capable | Limited | Not practical |
|---|---|---|---|
| Image classification, YOLO26n-cls | up to 250 ms per image | up to 1.5 s | slower |
| Object detection, YOLO26n | at least 4 FPS at 320 px (real-time at 15 FPS) | 0.5 to 4 FPS | below 0.5 FPS |
| Object tracking (estimate) | at least 8 FPS (real-time at 15 FPS) | 3 to 8 FPS: counting only | below 3 FPS |
| Body pose, 320 px | at least 3 FPS (real-time at 10 FPS) | 0.5 to 3 FPS: photos only | below 0.5 FPS |
| Segmentation, 320 px | at least 2 FPS (video at 8 FPS) | 0.3 to 2 FPS | below 0.3 FPS |
| Sound, 1 s window | up to 50% CPU duty (always-on below 5%) | 50 to 100%: record first, process later | slower than real time |
| LLM generation | at least 4 tokens/s (about reading speed) | 1.5 to 4 tokens/s | below 1.5 tokens/s |
| Reading documents (RAG), 1,000 tokens | up to 10 s | up to 60 s | slower |
| Image to text (VLM) | up to 8 s per photo | up to 45 s | slower |
| Live camera, detection and tracking | at least 10 FPS end to end | 3 to 10 FPS | below 3 FPS |
| Sensor AI, nonstop 50 Hz activity recognition | up to 10% CPU duty (always-on below 1%) | 10 to 50% | above 50% |
| Motion sensors | at least 40 Hz (fall detection needs the rate; a gyroscope helps) | 15 to 40 Hz: steps only | below 15 Hz or no data |
| Location | accuracy up to 20 m with a first fix within 15 s | 20 to 100 m (likely Wi-Fi or cell, not GPS), or a slow first fix | coarser than 100 m |
| Heat endurance | keeps at least 85% of the early peak | 65 to 85% | below 65% |

Browser numbers are usually lower than native apps on the same phone, so treat
them as an honest lower bound.

## Privacy and data use

- Everything runs locally. Results stay in the page until you download the JSON
  or copy a share link; a share link stores the results in the URL fragment
  (`#r=...`), which browsers never send to the server.
- Live tests (camera, motion, location, microphone) start only after a consent
  step that explains the permission. Frames, samples, recordings and
  coordinates are processed in memory and never saved, sent or added to
  reports; only timing and accuracy numbers are kept.
- No analytics, no cookies, no third-party scripts.
- Settings applied from Tune and the listening-station log stay in this
  browser's local storage; both can be removed from the page.
- Download sizes are shown before a test starts. Vision and sound models (4 to
  20 MB each) and the runtimes are cached by the browser; GGUF models are cached
  in the browser's private storage (OPFS) and can be deleted from the page.

## How it works

- **No build step.** Plain HTML, CSS and ES modules; `vendor/` holds the runtime
  files copied from npm, so the folder can be served as-is.
- **Threads on a static host.** WebAssembly threads need `SharedArrayBuffer`,
  which needs a cross-origin isolated page (COOP + COEP headers). GitHub Pages
  cannot send custom headers, so `coi.js` registers `sw.js`, a service worker
  that adds the headers, and reloads once. The same worker keeps the app for
  offline use: the page files are cached as one versioned set at install and
  served from it, so a slow or broken connection can never mix two versions;
  a new version installs in the background and the page offers a reload. The
  about section says whether the page and Lite mode are ready offline, and the
  listening station says the same for its chosen analysis. `_headers` (Cloudflare Pages, Netlify) and `.htaccess` (Apache,
  LiteSpeed) give native headers on hosts that support them.
- **Kernels.** `kernels/kernels.c` is built with plain clang and wasm-ld, no
  Emscripten and no libc, into three ~4 KB modules. Each benchmark runs in its
  own Web Worker; the all-thread runs share a wall-clock start and end so the
  per-thread rates add up honestly.
- **Sound without a DSP library.** The EfficientAT export puts pre-emphasis, the
  STFT, Kaldi mel banks and log scaling inside the ONNX graph, so the page only
  resamples audio to 32 kHz mono.
- **Old browsers.** Without WebAssembly SIMD the model tests are skipped and the
  page says why; the scalar CPU kernels still run. Safari and browsers without
  JSPI or relaxed SIMD use the wllama compat build.

## Run it locally

```bash
git clone https://github.com/dwiahmaddzul/permacomptest
cd permacomptest
node scripts/serve.mjs            # http://localhost:8080 with COOP/COEP headers
node scripts/serve.mjs --no-coi   # like GitHub Pages: the service worker isolates the page
```

Any static server works; Node 18 or newer is only needed for the helper scripts.

### Maintenance

```bash
npm install                       # runtime packages and the test driver
npm run vendor                    # refresh vendor/ from node_modules
bash kernels/build.sh             # rebuild wasm/kernels-*.wasm (clang with the wasm32 target + wasm-ld)
# after changing any page file: bump SHELL in sw.js and SHELL_VERSION in js/version.js together
# files under models/ are cached for good once downloaded: give a changed model a new file name
python3 scripts/export_models.py  # re-export the YOLO models (needs ultralytics, onnx, onnxslim)
python3 -I scripts/export_audio_model.py --name mn04_as --weights mn04_as_mAP_432.pt \
  --labels class_labels_indices.csv --out models/efficientat-mn04.onnx
python3 scripts/make_test_gguf.py test/fixtures/tiny-random-llama.gguf
# int8 versions for /optimize: coco128 (Ultralytics assets) and ESC-50 clips, read only, never shipped
python3 -I scripts/quantize_models.py --coco path/to/coco128 --esc50 path/to/ESC-50/audio \
  --esc50-calib scripts/esc50-calib.txt --esc50-eval scripts/esc50-eval.txt
```

### Tests

`test/smoke.mjs` drives a local Chrome through the presets and then every
offline test (the VLM needs Hugging Face, so it is left out), including Tune and
the LLM path with a tiny random-weight GGUF fixture. It checks the grade, the
recipe and its profile file, the station's dark screen and battery saver, a
reload and run on the static-host setup with the server stopped, as in the
field, a Lite run followed by *Continue the grading*, and a two-question chat
with the test model (whose vocabulary has ASCII byte tokens, so any typed text
can be tokenized). On `/optimize` it measures both versions of both models,
applies int8, and checks that the live camera and the station then load the
int8 files, and that the page also opens through the service worker when typed
without the trailing slash. The live tests run against
Chrome's fake camera and microphone, synthetic `devicemotion` events and an
emulated location, through their consent panels; the test also checks that no
coordinates reach the report. It checks the share link round trip and the
service-worker isolation path, and saves screenshots to `test/out/`.

```bash
PORT=8080 node scripts/serve.mjs & PORT=8081 node scripts/serve.mjs --no-coi &
CHROME=/path/to/chrome node test/smoke.mjs
```

## Results file

`Download JSON` saves a `permacomptest/1` document with the device profile,
every measurement and the per-run timings, the device grade and the Tune
results, for collecting results across devices. `/optimize` has its own
`permacomptest-optimize/1` file.

## Ideas and roadmap

- Speech recognition real-time factor (Whisper tiny or Moonshine) for field
  interviews and voice notes
- Bird-specific classifiers (BirdNET, Perch) next to the general AudioSet tagger
- OCR, monocular depth and face detection rows in the capability map
- Text embeddings and a small on-device RAG demo over field notes
- WebGPU runs for the vision models, and audio or video input to multimodal models
- Lumbung HP (a phone barn): compare several retired phones and share out the
  roles (one listens, one counts, one logs), with results passed between phones
  by QR code, no internet needed
- A measured llama.cpp thread sweep in Tune when a language model is already saved
- More versions on `/optimize`: int8 pose and segmentation models, and WebGPU runs where available
- Firmware for the microcontroller protocol on ESP32-S3, RP2350 and nRF52840, with the same kernels as the browser build, plus a current-sensor probe for energy per inference
- Compass (magnetometer), ambient light and barometer rows where browsers expose them
- A trained activity model from a public dataset (UCI HAR) next to the synthetic one
- Energy per inference from the battery drop during long runs
- An opt-in community "old phone census": a shared results table, and a dataset
  of what retired phones can still do

## Licence

Code: MIT, see `LICENSE`. Bundled runtimes, models and the test photo keep their
own licences, see `THIRD_PARTY_NOTICES.md`. The Ultralytics YOLO weights and the
sample photo are AGPL-3.0; the EfficientAT weights are MIT; the AudioSet class
names are CC BY-SA 4.0.

Made by Dwi Ahmad Dzulhijjah.

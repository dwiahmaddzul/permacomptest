# Microcontroller results protocol (`pct` 1)

PermaCompTest can read benchmark results from a microcontroller board over
USB. The page uses Web Serial (Chrome or Edge on a computer), only **reads**,
and never writes firmware. Any firmware that prints the lines below can show
up next to the phone results, whatever toolchain built it (ESP-IDF, Pico SDK,
Arduino, Zephyr, MicroPython, Zig, ...).

## Wire format

- 115200 baud, 8N1, UTF-8.
- One JSON object per line, ending in `\n`. Lines that are not JSON objects
  with `"pct": 1` are ignored, so boot logs and debug prints can stay.
- The page stops reading after a `done` message, after 60 seconds, or when the
  visitor presses Stop. Many ESP32 boards reset when the port opens; printing
  the results right after boot works well.

## Messages

| `type` | Fields | Meaning |
|---|---|---|
| `hello` | `board`, `chip`, `mhz`, `ram_kb`, `flash_kb`, `fw` | Who is talking. Send once, first. |
| `bench` | `name`, `variant`, `value`, `unit`, `threads` | One measurement. Use the same names as the browser test where possible: `gemm_f32` (GFLOPS), `dot_i8` (GOPS), `mem_read` and `mem_copy` (GB/s). |
| `model` | `name`, `latency_ms`, `ram_kb`, `flash_kb`, `score`, `metric` | One model on the board, for example a keyword spotter or a bird detector. `score` with `metric` (such as `"ap"` or `"accuracy"`) is optional. |
| `power` | `mA`, `V`, `t_ms` | One reading from a current sensor (for example an INA219 or INA226 in the USB power line). The page averages them and estimates energy per inference as mean power x latency. |
| `done` | | Results are complete. |

Field names are lowercase with underscores; numbers are plain JSON numbers.
Unknown fields are ignored, so firmware can add its own.

## Example output

```
I (312) boot: ESP-IDF v5.x 2nd stage bootloader      <- ignored
{"pct":1,"type":"hello","board":"ESP32-S3 DevKitC-1","chip":"ESP32-S3","mhz":240,"ram_kb":512,"flash_kb":8192,"fw":"my-bench 0.1"}
{"pct":1,"type":"bench","name":"gemm_f32","variant":"scalar","value":0.21,"unit":"GFLOPS","threads":1}
{"pct":1,"type":"bench","name":"dot_i8","variant":"scalar","value":0.35,"unit":"GOPS","threads":1}
{"pct":1,"type":"bench","name":"mem_read","value":0.42,"unit":"GB/s","threads":1}
{"pct":1,"type":"model","name":"bird-tiny-cnn","latency_ms":21.5,"ram_kb":96,"flash_kb":14}
{"pct":1,"type":"power","mA":48.2,"V":5.02,"t_ms":12034}
{"pct":1,"type":"done"}
```

(The numbers above only show the format; they are not measurements.)

## Notes for firmware authors

- `kernels/kernels.c` is freestanding C (no libc), written for the browser's
  WebAssembly build. With small changes (exports, buffers, a timer) the same
  loops can be compiled for a microcontroller, so the GFLOPS and GB/s numbers
  compare like with like across a phone and a board.
- Time with the chip's own microsecond timer and report the median of several
  runs after a warm-up, as the browser test does.
- If a current sensor is attached, sample it while the model runs so that the
  energy estimate covers the inference.

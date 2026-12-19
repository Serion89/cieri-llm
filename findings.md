# Cieri Training Findings & Hardware Environment

## Hardware & Runtime
- **GPU**: NVIDIA GeForce RTX 4060 Laptop GPU (8GB VRAM)
- **PyTorch CUDA**: Enabled (`CUDA: True`)
- **Python**: 3.12 (Active)
- **Base / Existing Model**: `cieri_salivo_model/` (1.54B Parameters, Qwen2.5-Coder base architecture, Safetensors format, 3.08 GB)

## Discovered Library Ecosystem

### 1. Newly Created Standard Libraries (`C:\salivo-sdk-public\std\` and `C:\salivo\std\`)
- `args.sal`: CLI argument parsing (`args()`, flags, options)
- `browser.sal`: DOM manipulation, browser events, fetch API, timers for WebAssembly/JS targets
- `collections.sal`: `Vec<T>`, `Map<K, V>`, `Heap<T>`, `BTree<K, V>`, `Deq<T>`, `BtSet<T>`, algorithms
- `convert.sal`: Data conversions, hex, base64, numeric parses
- `core.sal`: `out`, `outln`, `assert`, `assertEq`, `Option`, `Result`, `Drop`
- `crypto.sal`: `sha256Hex`, `hmac`, `secSeed`, cryptographic primitives
- `csv.sal`: CSV parsing, encoding, streaming
- `datetime.sal`: Date parsing, formatting, timestamp operations
- `db.sal`: Database connection pools, query execution, transactions
- `encoding.sal`: UTF-8, binary codecs, byte buffers
- `fs.sal`: `open`, `close`, `read`, `write`, `pathExists`, `pathJoin`, `mkdir`, `removeFile`, `meta`, `dirList`
- `hash.sal`: MurmurHash, FNV, SipHash implementations
- `http.sal`: HTTP client/server, headers, request/response builders, status codes
- `ini.sal`: INI configuration parsing and serialization
- `io.sal`: Low-level I/O streams, buffers, read/write traits
- `iter.sal`: Iterator traits, map, filter, fold, zip
- `json.sal`: JSON parsing, object representation, serialization
- `log.sal`: Leveled logging (`debug`, `info`, `warn`, `error`)
- `math.sal`: `min`, `max`, `abs`, sqrt, trigonometric functions, linear algebra
- `mem.sal`: Raw memory allocation, buffer management, alignment
- `mongo.sal`: MongoDB client wire protocol, BSON serialization
- `net.sal`: `bind`, `listen`, `accept`, `tcpsendstr`, `tcprecvstr`, `Socket`, `TcpStream`, UDP
- `option.sal`: `some`, `none`, `unwrap`, `isSome`, `map`
- `prelude.sal`: `input`, `strint`, `strfloat`, `floatstr`, `str`
- `process.sal`: `exit`, `cwd`, `system`, process spawning, env vars
- `random.sal`: PRNG, uniform distribution, random integers/floats
- `regex.sal`: Regular expression matching, captures, replacements
- `result.sal`: `ok`, `err`, `isOk`, `isErr`, `unwrap`
- `runtime.sal`: Engine hooks, GC/Drop lifecycle, task scheduler
- `stats.sal`: Mean, median, standard deviation, variance
- `strings.sal`: `String`, `contains`, `trim`, `replace`, `split`, `toCString`
- `sync.sal`: Mutex, RwLock, Atomic counters, condition variables
- `sys.sal`: CPU info, OS detection, hardware queries
- `task.sal`: Task spawning, async execution, cancellation tokens
- `template.sal`: Template interpolation and view rendering
- `text.sal`: Text formatting, word wrapping, alignment
- `thread.sal`: Thread spawning, join, thread pools
- `time.sal`: Monotonic clock, sleep, duration timers
- `ui.sal`: Declarative UI elements, component trees, state management
- `uuid.sal`: UUID v4 generation and formatting
- `web.sal`: High-level Web application router, middlewares, WebSocket support

### 2. Examples & Demos in `C:\salivo\examples\` and `demos\`
- Official apps: `async_task_app`, `cli_app`, `config_driven_app`, `crud_app`, `desktop_app_skeleton`, `game_ecs_demo`, `hello_world_http`, `http_rest_api`, `postgres_app`, `rest_api_app`, `small_game_prototype`, `sqlite_app`, `sqlite_cli_app`
- Stage 36/37 advanced examples: `http2_multiplex.sal`, `http_server.sal`, `streaming_upload.sal`, `web_api.sal`, `cancellable_task.sal`, `channel_pipeline.sal`, `tcp_echo_server.sal`, `udp_client.sal`, `udp_server.sal`
- UI & Browser: `async_ui.sal`, `component_tree.sal`, `counter.sal`, `hello_ui.sal`, `todo_list.sal`, `spatial_website/frontend/client.sal`

### 3. Existing / Old Corpus
- `corpus/smart_ai_expert_code` (15 modules: language basics, collections, algorithms, traits/raii, file IO, networking, crypto, backend, frontend, system, markdown engine, minidb, http framework, chess engine, wire protocol)
- `corpus/to_train_llm_from_scratch` (30,000 verified files)

## Training Philosophy & Thinking (COT)
- Cieri must incorporate explicit reasoning: `<think>\n...\n</think>\n` before providing answers or writing Salivo code.
- Thinking must reflect:
  1. User intent & task requirements.
  2. Language rules: stream header imports (`><`), Zero-Underscore Type Law (PascalCase types only, no underscores), deterministic `impl Drop`, type conversions (`strint`, `strfloat`, etc.), postfix interpolation `{val:str}`.
  3. Module selection: choosing the right standard library (`salivo.std.http`, `salivo.std.ui`, `salivo.std.db`, `salivo.std.task`, etc.).
  4. Algorithm & edge-case design.
  5. Verification steps.

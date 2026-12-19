# Cieri Salivo AI Comprehensive Continuous Training Plan

## Goal
Execute continuous, multi-cycle advanced training on Cieri-1.5B until quota runs out, integrating both all newly created libraries (C:\salivo\std, C:\salivo-sdk-public\std, C:\salivo\examples, C:\salivo\demos) and old libraries (corpus/smart_ai_expert_code, corpus/to_train_llm_from_scratch, 30,000+ files).
Crucially, teach Cieri:
1. Complete API mastery of all 41+ Salivo standard libraries and real-world architectures.
2. Explicit Chain-of-Thought thinking (`<think>...</think>`) for problem decomposition, syntax rules verification, and step-by-step logic.
3. Instruction following: strictly obeying developer directives, system prompts, Zero-Underscore Type Law, deterministic RAII Drop, stream header imports (`><`), and postfix operators.
4. Continuous multi-stage training cycles, iterative fine-tuning passes, weight merging, and continuous validation.

## Phases

### Phase 1: Environment & Resource Audit
- [x] Check PyTorch CUDA availability and GPU specs (RTX 4060 8GB).
- [x] Check if engine server is running on port 4242 and verify ports (Port 4242 free).
- [x] Check Salivo compiler (`sf.exe`) accessibility (Found at C:\salivo-sdk-public\bin\sf.exe).
- Status: complete

### Phase 2: Ingestion & Analysis of All Libraries (New & Old)
- [x] Ingest all 41 Salivo standard libraries (`C:\salivo-sdk-public\std` and `C:\salivo\std`).
- [x] Ingest new examples and demos (`C:\salivo\examples`, `C:\salivo\demos\spatial_website`).
- [x] Map against old libraries in `corpus/smart_ai_expert_code` (01-15) and `corpus/to_train_llm_from_scratch`.
- [x] Document library signatures, modules, types, and function APIs in `corpus/salivo_library_registry.json`.
- Status: complete

### Phase 3: Comprehensive Multi-Modal Dataset Generation (Thinking + Instruction + Code)
- [x] Design high-intelligence thinking prompt format (`<think>...</think>`).
- [x] Create synthetic reasoning & thinking datasets for every library:
  - Deep architectural reasoning (networking, concurrency, memory, databases, UI, web).
  - Chain-of-thought debugging and compiler error resolution.
  - Step-by-step verification of Zero-Underscore Type Law, stream headers `><`, `Drop` trait, and type safety.
- [x] Generate comprehensive conversational and multi-turn instruction datasets incorporating all new and old libraries.
- [x] Build unified, high-density JSONL training datasets (`datasets/cieri_mastery_cot_sft.jsonl`, 1133 instances).
- Status: complete

### Phase 4: Multi-Cycle Progressive Model Training & Fine-Tuning
- [x] Build `cieri/continuous_trainer.py` with response-only loss masking, LoRA r=32 alpha=64, mixed precision FP16, and weight merging.
- [x] Cycle 1: Core Thinking & Library Foundation SFT (1,133 COT pairs, 2 epochs - complete & merged into cieri_salivo_model).
- [/] Cycle 2: Advanced Real-World Architectures (3,613 COT samples, 1 epoch, 451 steps - currently training in background).
- [ ] Cycle 3: Strict Instruction Following, Zero-Rail Freedom, & Edge-Case Bug Fixing.
- [ ] Cycle 4: Full Consolidation & Final Standalone Weight Merge.
- Status: cycle_2_in_progress

### Phase 5: Verification, Benchmarking, & Native Engine Validation
- [ ] Test model inference directly on complex prompts with thinking and Salivo generation.
- [ ] Validate generated code against Salivo compiler rules.
- [ ] Verify local engine server compatibility and responsiveness.
- [ ] Log metrics and iterate training until quota limit.
- Status: pending

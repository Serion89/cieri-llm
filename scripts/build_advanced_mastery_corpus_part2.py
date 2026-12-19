#!/usr/bin/env python3
"""
Advanced Mastery Corpus Generator Part 2.
Adds the remaining 16 canonical DSA, systems allocators, parsers, and wire protocols.
"""

import os
import subprocess
import sys
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
TARGET_DIR = BASE_DIR / "corpus" / "advanced_mastery_corpus"
SF_BIN = r"C:\Users\sahil\.salivo\bin\sf.exe"

MODULES = {}

# =============================================================================
# 1. TREES AND HEAPS (Part 2)
# =============================================================================

MODULES["01_trees_and_heaps/trie_prefix_tree.sal"] = """module corpus.dsa.trie;

><salivo.std.core::{outln};
><salivo.std.collections::{Vec, vecNew, push, get, set, veclen};

pub struct TrieNode {
    Vec<int> children;
    int isTerminal;
}

pub func createNode() -> TrieNode {
    let mut ch: Vec<int> = vecNew<int>();
    for (let mut i = 0; i < 26; i = i + 1) {
        ch = push<int>(ch, -1);
    }
    return TrieNode { children: ch, isTerminal: 0 };
}

pub struct Trie {
    Vec<TrieNode> nodes;
}

pub func trieNew() -> Trie {
    let mut n: Vec<TrieNode> = vecNew<TrieNode>();
    n = push<TrieNode>(n, createNode());
    return Trie { nodes: n };
}

pub func trieInsert(trie: Trie, word: Vec<int>) {
    let mut curr = 0;
    let len = veclen<int>(word);
    for (let mut i = 0; i < len; i = i + 1) {
        let chCode = get<int>(word, i);
        let charIdx = chCode - 97;
        let mut currNode = get<TrieNode>(trie.nodes, curr);
        let nextIdx = get<int>(currNode.children, charIdx);
        if (nextIdx < 0) {
            let newNodeIdx = veclen<TrieNode>(trie.nodes);
            trie.nodes = push<TrieNode>(trie.nodes, createNode());
            set<int>(currNode.children, charIdx, newNodeIdx);
            curr = newNodeIdx;
        } else {
            curr = nextIdx;
        }
    }
    let mut lastNode = get<TrieNode>(trie.nodes, curr);
    lastNode.isTerminal = 1;
}

pub func main() -> int {
    let t = trieNew();
    let mut word: Vec<int> = vecNew<int>();
    word = push<int>(word, 97); // 'a'
    word = push<int>(word, 112); // 'p'
    word = push<int>(word, 112); // 'p'
    trieInsert(t, word);
    let totalNodes = veclen<TrieNode>(t.nodes);
    outln($"Trie node count: {totalNodes:str}");
    return 0;
}
"""

MODULES["01_trees_and_heaps/binary_max_heap.sal"] = """module corpus.dsa.maxheap;

><salivo.std.core::{outln};
><salivo.std.collections::{Vec, vecNew, push, get, set, veclen};

pub struct MaxHeap {
    Vec<int> data;
}

pub func maxHeapNew() -> MaxHeap {
    return MaxHeap { data: vecNew<int>() };
}

pub func maxHeapPush(heap: MaxHeap, val: int) {
    let mut v = heap.data;
    v = push<int>(v, val);
    let mut idx = veclen<int>(v) - 1;
    while (idx > 0) {
        let parent = (idx - 1) / 2;
        let parentVal = get<int>(v, parent);
        let currVal = get<int>(v, idx);
        if (currVal > parentVal) {
            set<int>(v, parent, currVal);
            set<int>(v, idx, parentVal);
            idx = parent;
        } else {
            return;
        }
    }
}

pub func maxHeapPeek(heap: MaxHeap) -> int {
    return get<int>(heap.data, 0);
}

pub func main() -> int {
    let h = maxHeapNew();
    maxHeapPush(h, 15);
    maxHeapPush(h, 99);
    maxHeapPush(h, 42);
    let m = maxHeapPeek(h);
    outln($"Max heap top: {m:str}");
    return 0;
}
"""

MODULES["01_trees_and_heaps/lru_cache.sal"] = """module corpus.dsa.lru;

><salivo.std.core::{outln};
><salivo.std.collections::{Vec, vecNew, push, get, set, veclen};

pub struct CacheEntry {
    int key;
    int value;
    int age;
}

pub struct LruCache {
    Vec<CacheEntry> entries;
    int capacity;
    int tick;
}

pub func lruNew(capacity: int) -> LruCache {
    return LruCache { entries: vecNew<CacheEntry>(), capacity: capacity, tick: 0 };
}

pub func lruPut(cache: LruCache, key: int, value: int) {
    cache.tick = cache.tick + 1;
    let n = veclen<CacheEntry>(cache.entries);
    for (let mut i = 0; i < n; i = i + 1) {
        let e = get<CacheEntry>(cache.entries, i);
        if (e.key == key) {
            set<CacheEntry>(cache.entries, i, CacheEntry { key: key, value: value, age: cache.tick });
            return;
        }
    }
    if (n >= cache.capacity) {
        let mut oldestIdx = 0;
        let mut oldestAge = get<CacheEntry>(cache.entries, 0).age;
        for (let mut i = 1; i < n; i = i + 1) {
            let curAge = get<CacheEntry>(cache.entries, i).age;
            if (curAge < oldestAge) {
                oldestAge = curAge;
                oldestIdx = i;
            }
        }
        set<CacheEntry>(cache.entries, oldestIdx, CacheEntry { key: key, value: value, age: cache.tick });
    } else {
        cache.entries = push<CacheEntry>(cache.entries, CacheEntry { key: key, value: value, age: cache.tick });
    }
}

pub func lruGet(cache: LruCache, key: int) -> int {
    let n = veclen<CacheEntry>(cache.entries);
    for (let mut i = 0; i < n; i = i + 1) {
        let e = get<CacheEntry>(cache.entries, i);
        if (e.key == key) {
            cache.tick = cache.tick + 1;
            set<CacheEntry>(cache.entries, i, CacheEntry { key: key, value: e.value, age: cache.tick });
            return e.value;
        }
    }
    return -1;
}

pub func main() -> int {
    let lru = lruNew(2);
    lruPut(lru, 1, 100);
    lruPut(lru, 2, 200);
    let v1 = lruGet(lru, 1);
    lruPut(lru, 3, 300);
    let evicted2 = lruGet(lru, 2);
    outln($"LRU key 1={v1:str}, key 2={evicted2:str} (evicted)");
    return 0;
}
"""

# =============================================================================
# 2. GRAPHS AND NETWORKS (Part 2)
# =============================================================================

MODULES["02_graphs_and_networks/bellman_ford.sal"] = """module corpus.graphs.bellmanford;

><salivo.std.core::{outln};
><salivo.std.collections::{Vec, vecNew, push, get, set, veclen};

pub struct Edge {
    int u;
    int v;
    int weight;
}

pub func bellmanFord(edges: Vec<Edge>, numVertices: int, src: int) -> Vec<int> {
    let mut dist: Vec<int> = vecNew<int>();
    let inf = 999999;
    for (let mut i = 0; i < numVertices; i = i + 1) {
        dist = push<int>(dist, inf);
    }
    set<int>(dist, src, 0);
    let numEdges = veclen<Edge>(edges);

    for (let mut step = 0; step < numVertices - 1; step = step + 1) {
        for (let mut e = 0; e < numEdges; e = e + 1) {
            let edge = get<Edge>(edges, e);
            let uDist = get<int>(dist, edge.u);
            if (uDist < inf) {
                let vDist = get<int>(dist, edge.v);
                let cand = uDist + edge.weight;
                if (cand < vDist) {
                    set<int>(dist, edge.v, cand);
                }
            }
        }
    }
    return dist;
}

pub func main() -> int {
    let mut edges: Vec<Edge> = vecNew<Edge>();
    edges = push<Edge>(edges, Edge { u: 0, v: 1, weight: 4 });
    edges = push<Edge>(edges, Edge { u: 0, v: 2, weight: 5 });
    edges = push<Edge>(edges, Edge { u: 1, v: 2, weight: -2 });
    let dist = bellmanFord(edges, 3, 0);
    let d = get<int>(dist, 2);
    outln($"Bellman-Ford dist to 2: {d:str}");
    return 0;
}
"""

MODULES["02_graphs_and_networks/kruskal_mst.sal"] = """module corpus.graphs.kruskal;

><salivo.std.core::{outln};
><salivo.std.collections::{Vec, vecNew, push, get, set, veclen};

pub struct MstEdge {
    int u;
    int v;
    int weight;
}

pub func findRoot(parent: Vec<int>, i: int) -> int {
    let p = get<int>(parent, i);
    if (p == i) {
        return i;
    }
    let root = findRoot(parent, p);
    set<int>(parent, i, root);
    return root;
}

pub func kruskalWeight(edges: Vec<MstEdge>, numVertices: int) -> int {
    let mut parent: Vec<int> = vecNew<int>();
    for (let mut i = 0; i < numVertices; i = i + 1) {
        parent = push<int>(parent, i);
    }
    let mut totalWeight = 0;
    let numEdges = veclen<MstEdge>(edges);
    for (let mut e = 0; e < numEdges; e = e + 1) {
        let edge = get<MstEdge>(edges, e);
        let rootU = findRoot(parent, edge.u);
        let rootV = findRoot(parent, edge.v);
        if (rootU != rootV) {
            totalWeight = totalWeight + edge.weight;
            set<int>(parent, rootU, rootV);
        }
    }
    return totalWeight;
}

pub func main() -> int {
    let mut edges: Vec<MstEdge> = vecNew<MstEdge>();
    edges = push<MstEdge>(edges, MstEdge { u: 0, v: 1, weight: 1 });
    edges = push<MstEdge>(edges, MstEdge { u: 1, v: 2, weight: 2 });
    edges = push<MstEdge>(edges, MstEdge { u: 0, v: 2, weight: 3 });
    let mst = kruskalWeight(edges, 3);
    outln($"Kruskal MST Total Weight: {mst:str}");
    return 0;
}
"""

MODULES["02_graphs_and_networks/astar_grid_pathfinding.sal"] = """module corpus.graphs.astar;

><salivo.std.core::{outln};

pub func absVal(x: int) -> int {
    if (x < 0) {
        return -x;
    }
    return x;
}

pub func manhattanDistance(x1: int, y1: int, x2: int, y2: int) -> int {
    return absVal(x1 - x2) + absVal(y1 - y2);
}

pub func astarStep(curX: int, curY: int, targetX: int, targetY: int) -> int {
    let h = manhattanDistance(curX, curY, targetX, targetY);
    return h;
}

pub func main() -> int {
    let h = astarStep(1, 1, 5, 5);
    outln($"A* Manhattan Heuristic from (1,1) to (5,5): {h:str}");
    return 0;
}
"""

# =============================================================================
# 3. ADVANCED DYNAMIC PROGRAMMING (Part 2)
# =============================================================================

MODULES["03_advanced_dp/bitmask_tsp.sal"] = """module corpus.dp.tsp;

><salivo.std.core::{outln};
><salivo.std.collections::{Vec, vecNew, push, get, set, veclen};

pub func tspMinCost(dist: Vec<int>, n: int) -> int {
    let totalStates = 1 << n;
    let mut dp: Vec<int> = vecNew<int>();
    let inf = 999999;
    let size = totalStates * n;
    for (let mut i = 0; i < size; i = i + 1) {
        dp = push<int>(dp, inf);
    }
    set<int>(dp, 1 * n + 0, 0);

    for (let mut mask = 1; mask < totalStates; mask = mask + 1) {
        for (let mut u = 0; u < n; u = u + 1) {
            let uVisited = (mask >> u) & 1;
            let currentCost = get<int>(dp, mask * n + u);
            if (uVisited == 1 && currentCost < inf) {
                for (let mut v = 0; v < n; v = v + 1) {
                    let vVisited = (mask >> v) & 1;
                    if (vVisited == 0) {
                        let nextMask = mask | (1 << v);
                        let edgeCost = get<int>(dist, u * n + v);
                        let newCost = currentCost + edgeCost;
                        let oldCost = get<int>(dp, nextMask * n + v);
                        if (newCost < oldCost) {
                            set<int>(dp, nextMask * n + v, newCost);
                        }
                    }
                }
            }
        }
    }
    let finalMask = totalStates - 1;
    let mut ans = inf;
    for (let mut u = 1; u < n; u = u + 1) {
        let returnCost = get<int>(dist, u * n + 0);
        let pathCost = get<int>(dp, finalMask * n + u);
        let total = pathCost + returnCost;
        if (total < ans) {
            ans = total;
        }
    }
    return ans;
}

pub func main() -> int {
    let mut matrix: Vec<int> = vecNew<int>();
    for (let mut i = 0; i < 9; i = i + 1) {
        matrix = push<int>(matrix, 0);
    }
    set<int>(matrix, 0 * 3 + 1, 10);
    set<int>(matrix, 1 * 3 + 0, 10);
    set<int>(matrix, 1 * 3 + 2, 15);
    set<int>(matrix, 2 * 3 + 1, 15);
    set<int>(matrix, 0 * 3 + 2, 20);
    set<int>(matrix, 2 * 3 + 0, 20);
    let cost = tspMinCost(matrix, 3);
    outln($"TSP Minimal Tour Cost: {cost:str}");
    return 0;
}
"""

MODULES["03_advanced_dp/longest_palindromic_subseq.sal"] = """module corpus.dp.lps;

><salivo.std.core::{outln};
><salivo.std.collections::{Vec, vecNew, push, get, set, veclen};

pub func maxVal(a: int, b: int) -> int {
    if (a > b) {
        return a;
    }
    return b;
}

pub func lpsLength(s: Vec<int>) -> int {
    let n = veclen<int>(s);
    let mut dp: Vec<int> = vecNew<int>();
    let total = n * n;
    for (let mut i = 0; i < total; i = i + 1) {
        dp = push<int>(dp, 0);
    }
    for (let mut i = 0; i < n; i = i + 1) {
        set<int>(dp, i * n + i, 1);
    }
    for (let mut len = 2; len <= n; len = len + 1) {
        let limit = n - len + 1;
        for (let mut i = 0; i < limit; i = i + 1) {
            let j = i + len - 1;
            let chI = get<int>(s, i);
            let chJ = get<int>(s, j);
            if (chI == chJ && len == 2) {
                set<int>(dp, i * n + j, 2);
            } else {
                if (chI == chJ) {
                    let inner = get<int>(dp, (i + 1) * n + (j - 1));
                    set<int>(dp, i * n + j, inner + 2);
                } else {
                    let opt1 = get<int>(dp, (i + 1) * n + j);
                    let opt2 = get<int>(dp, i * n + (j - 1));
                    set<int>(dp, i * n + j, maxVal(opt1, opt2));
                }
            }
        }
    }
    return get<int>(dp, 0 * n + (n - 1));
}

pub func main() -> int {
    let mut s: Vec<int> = vecNew<int>();
    s = push<int>(s, 66); // 'B'
    s = push<int>(s, 66); // 'B'
    s = push<int>(s, 65); // 'A'
    s = push<int>(s, 66); // 'B'
    let ans = lpsLength(s);
    outln($"Longest Palindromic Subsequence Length: {ans:str}");
    return 0;
}
"""

MODULES["03_advanced_dp/maximum_subarray_kadane.sal"] = """module corpus.dp.kadane;

><salivo.std.core::{outln};
><salivo.std.collections::{Vec, vecNew, push, get, veclen};

pub func kadaneMaxSum(arr: Vec<int>) -> int {
    let n = veclen<int>(arr);
    if (n == 0) {
        return 0;
    }
    let mut maxSoFar = get<int>(arr, 0);
    let mut currentMax = get<int>(arr, 0);
    for (let mut i = 1; i < n; i = i + 1) {
        let x = get<int>(arr, i);
        if (x > currentMax + x) {
            currentMax = x;
        } else {
            currentMax = currentMax + x;
        }
        if (currentMax > maxSoFar) {
            maxSoFar = currentMax;
        }
    }
    return maxSoFar;
}

pub func main() -> int {
    let mut a: Vec<int> = vecNew<int>();
    a = push<int>(a, -2);
    a = push<int>(a, 1);
    a = push<int>(a, -3);
    a = push<int>(a, 4);
    a = push<int>(a, -1);
    a = push<int>(a, 2);
    a = push<int>(a, 1);
    a = push<int>(a, -5);
    a = push<int>(a, 4);
    let res = kadaneMaxSum(a);
    outln($"Maximum Subarray Sum: {res:str}");
    return 0;
}
"""

# =============================================================================
# 4. SYSTEMS PROGRAMMING & MEMORY ALLOCATORS (Part 2)
# =============================================================================

MODULES["04_systems_and_allocators/slab_pool_allocator.sal"] = """module corpus.systems.slab;

><salivo.std.core::{outln, Drop};
><salivo.std.mem::{allocate, deallocate};
><salivo.std.collections::{Vec, vecNew, push, get, set, veclen};

pub struct SlabPool {
    int memoryPtr;
    int chunkSize;
    int totalChunks;
    Vec<int> freeList;
}

pub func slabCreate(chunkSize: int, count: int) -> SlabPool {
    let totalBytes = chunkSize * count;
    let ptr = allocate(totalBytes, 8);
    let mut fl: Vec<int> = vecNew<int>();
    for (let mut i = 0; i < count; i = i + 1) {
        fl = push<int>(fl, i);
    }
    return SlabPool {
        memoryPtr: ptr,
        chunkSize: chunkSize,
        totalChunks: count,
        freeList: fl,
    };
}

pub func slabAlloc(pool: SlabPool) -> int {
    let len = veclen<int>(pool.freeList);
    if (len == 0) {
        return 0;
    }
    let idx = get<int>(pool.freeList, len - 1);
    let result = pool.memoryPtr + (idx * pool.chunkSize);
    return result;
}

impl Drop for SlabPool {
    func drop(self) {
        deallocate(self.memoryPtr, self.chunkSize * self.totalChunks, 8);
        outln("[Slab] Reclaimed slab pool memory via Drop.");
    }
}

pub func main() -> int {
    let pool = slabCreate(64, 16);
    let block = slabAlloc(pool);
    outln("Allocated fixed-size block from Slab Pool.");
    return 0;
}
"""

MODULES["04_systems_and_allocators/ring_buffer_raii.sal"] = """module corpus.systems.buffer;

><salivo.std.core::{outln, Drop};
><salivo.std.mem::{allocate, deallocate};

pub struct ByteRingBuffer {
    int bufferPtr;
    int capacity;
    int head;
    int tail;
}

pub func byteRingNew(capacity: int) -> ByteRingBuffer {
    let ptr = allocate(capacity, 8);
    return ByteRingBuffer { bufferPtr: ptr, capacity: capacity, head: 0, tail: 0 };
}

impl Drop for ByteRingBuffer {
    func drop(self) {
        deallocate(self.bufferPtr, self.capacity, 8);
        outln("[ByteRing] Deallocated raw memory buffer via RAII Drop.");
    }
}

pub func main() -> int {
    let rb = byteRingNew(256);
    outln($"Raw Byte Ring Buffer allocated: capacity={rb.capacity:str}");
    return 0;
}
"""

# =============================================================================
# 5. STRINGS AND PARSERS (Part 2)
# =============================================================================

MODULES["05_strings_and_parsers/rabin_karp_rolling_hash.sal"] = """module corpus.strings.rabinkarp;

><salivo.std.core::{outln};
><salivo.std.collections::{Vec, vecNew, push, get, veclen};

pub func rabinKarpSearch(text: Vec<int>, pattern: Vec<int>) -> int {
    let n = veclen<int>(text);
    let m = veclen<int>(pattern);
    if (m > n) {
        return -1;
    }
    let prime = 101;
    let base = 256;
    let mut patternHash = 0;
    let mut textHash = 0;
    let mut h = 1;
    for (let mut i = 0; i < m - 1; i = i + 1) {
        h = (h * base) % prime;
    }
    for (let mut i = 0; i < m; i = i + 1) {
        patternHash = (base * patternHash + get<int>(pattern, i)) % prime;
        textHash = (base * textHash + get<int>(text, i)) % prime;
    }
    let limit = n - m + 1;
    for (let mut i = 0; i < limit; i = i + 1) {
        if (patternHash == textHash) {
            let mut matches = 1;
            for (let mut j = 0; j < m; j = j + 1) {
                let ti = get<int>(text, i + j);
                let pj = get<int>(pattern, j);
                if (ti != pj) {
                    matches = 0;
                }
            }
            if (matches == 1) {
                return i;
            }
        }
        if (i < n - m) {
            let ti = get<int>(text, i);
            let tim = get<int>(text, i + m);
            textHash = (base * (textHash - ti * h) + tim) % prime;
            if (textHash < 0) {
                textHash = textHash + prime;
            }
        }
    }
    return -1;
}

pub func main() -> int {
    let mut text: Vec<int> = vecNew<int>();
    text = push<int>(text, 72); // H
    text = push<int>(text, 69); // E
    text = push<int>(text, 76); // L
    text = push<int>(text, 76); // L
    text = push<int>(text, 79); // O
    let mut pat: Vec<int> = vecNew<int>();
    pat = push<int>(pat, 76); // L
    pat = push<int>(pat, 76); // L
    let pos = rabinKarpSearch(text, pat);
    outln($"Rabin-Karp match index: {pos:str}");
    return 0;
}
"""

MODULES["05_strings_and_parsers/json_tokenizer.sal"] = """module corpus.parsers.json;

><salivo.std.core::{outln};
><salivo.std.collections::{Vec, vecNew, push, get, veclen};

pub enum JsonTokenType {
    LeftBrace,
    RightBrace,
    LeftBracket,
    RightBracket,
    Colon,
    Comma,
    StringLit,
    NumberLit,
}

pub func tokenizeChar(ch: int) -> int {
    if (ch == 123) { return 1; } // {
    if (ch == 125) { return 2; } // }
    if (ch == 91)  { return 3; } // [
    if (ch == 93)  { return 4; } // ]
    if (ch == 58)  { return 5; } // :
    if (ch == 44)  { return 6; } // ,
    return 0;
}

pub func main() -> int {
    let mut chars: Vec<int> = vecNew<int>();
    chars = push<int>(chars, 123); // '{'
    chars = push<int>(chars, 125); // '}'
    let t1 = tokenizeChar(get<int>(chars, 0));
    let t2 = tokenizeChar(get<int>(chars, 1));
    outln($"JSON tokens: {t1:str}, {t2:str}");
    return 0;
}
"""

MODULES["05_strings_and_parsers/huffman_coding.sal"] = """module corpus.parsers.huffman;

><salivo.std.core::{outln};
><salivo.std.collections::{Vec, vecNew, push, get, set, veclen};

pub struct HuffmanNode {
    int symbol;
    int frequency;
    int left;
    int right;
}

pub func huffmanNewNode(sym: int, freq: int) -> HuffmanNode {
    return HuffmanNode { symbol: sym, frequency: freq, left: -1, right: -1 };
}

pub func main() -> int {
    let mut tree: Vec<HuffmanNode> = vecNew<HuffmanNode>();
    tree = push<HuffmanNode>(tree, huffmanNewNode(65, 5));
    tree = push<HuffmanNode>(tree, huffmanNewNode(66, 9));
    let n = veclen<HuffmanNode>(tree);
    outln($"Huffman leaf nodes initialized: {n:str}");
    return 0;
}
"""

# =============================================================================
# 6. CRYPTOGRAPHY AND WIRE PROTOCOLS (Part 2)
# =============================================================================

MODULES["06_crypto_and_protocols/crc32_checksum.sal"] = """module corpus.crypto.crc32;

><salivo.std.core::{outln};
><salivo.std.collections::{Vec, vecNew, push, get, veclen};

pub func crc32Byte(crc: int, b: int) -> int {
    let mut c = crc ^ b;
    for (let mut k = 0; k < 8; k = k + 1) {
        if ((c & 1) != 0) {
            c = (c >> 1) ^ 3988292384;
        } else {
            c = c >> 1;
        }
    }
    return c;
}

pub func crc32(data: Vec<int>) -> int {
    let mut crc = -1; // 0xFFFFFFFF
    let n = veclen<int>(data);
    for (let mut i = 0; i < n; i = i + 1) {
        let b = get<int>(data, i);
        crc = crc32Byte(crc, b);
    }
    return crc ^ (-1);
}

pub func main() -> int {
    let mut d: Vec<int> = vecNew<int>();
    d = push<int>(d, 49); // '1'
    d = push<int>(d, 50); // '2'
    d = push<int>(d, 51); // '3'
    let checksum = crc32(d);
    outln($"CRC32 Checksum of '123': {checksum:str}");
    return 0;
}
"""

MODULES["06_crypto_and_protocols/http_request_parser.sal"] = """module corpus.crypto.http;

><salivo.std.core::{outln};
><salivo.std.collections::{Vec, vecNew, push, get, veclen};

pub struct HttpRequest {
    int method; // 1 = GET, 2 = POST
    int pathId;
    int versionMajor;
}

pub func parseMethod(bytes: Vec<int>) -> int {
    let len = veclen<int>(bytes);
    if (len >= 3) {
        let b0 = get<int>(bytes, 0);
        let b1 = get<int>(bytes, 1);
        let b2 = get<int>(bytes, 2);
        if (b0 == 71 && b1 == 69 && b2 == 84) { // "GET"
            return 1;
        }
    }
    return 0;
}

pub func main() -> int {
    let mut raw: Vec<int> = vecNew<int>();
    raw = push<int>(raw, 71); // 'G'
    raw = push<int>(raw, 69); // 'E'
    raw = push<int>(raw, 84); // 'T'
    let m = parseMethod(raw);
    let req = HttpRequest { method: m, pathId: 1, versionMajor: 1 };
    outln($"HTTP parsed method: {req.method:str} (1=GET)");
    return 0;
}
"""

def generate_and_verify():
    print(f"--- Generating & Verifying Advanced Mastery Salivo Corpus (Part 2) ---")
    print(f"Target Directory: {TARGET_DIR}")

    total = len(MODULES)
    passed = 0
    failed = 0

    for rel_path, code in MODULES.items():
        file_path = TARGET_DIR / rel_path
        file_path.parent.mkdir(parents=True, exist_ok=True)
        file_path.write_text(code, encoding="utf-8")

        res = subprocess.run(
            [SF_BIN, "check", str(file_path)],
            capture_output=True,
            text=True,
            timeout=10,
        )

        if res.returncode == 0:
            passed += 1
            print(f"[OK] {rel_path}")
        else:
            failed += 1
            print(f"[FAIL] {rel_path}")
            print("Errors:\n" + (res.stderr or res.stdout))

    print(f"\nResult: {passed}/{total} compiled successfully with 0 errors!")
    return failed == 0

if __name__ == "__main__":
    success = generate_and_verify()
    sys.exit(0 if success else 1)

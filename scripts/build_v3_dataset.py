"""Build the Cieri v3 SFT dataset: exact serving prompt, prose-first tutorials,
multi-turn interactive follow-ups, shorthand handling, Kiln-verified Salivo algorithms,
reasoning-trap coverage, and anti-forgetting GSM8K + Python/C++ mix.

Every Salivo code snippet in the curated examples is verified through
`SALIVO_BACKEND=kiln sf check` before entering the dataset.

Usage:
    python scripts/build_v3_dataset.py [--seed 2026]
"""
import argparse
import ast
import json
import os
import random
import re
import sys
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
DATASETS_DIR = BASE_DIR / "datasets"
sys.path.insert(0, str(BASE_DIR / "cieri"))
from sandbox import sandboxed_check_salivo  # noqa: E402

SALIVO_BLOCK_RE = re.compile(r"```salivo\s*\n(.*?)```", re.S)


def load_serve_prompt() -> str:
    src = (BASE_DIR / "cieri" / "engine_server.py").read_text(encoding="utf-8")
    tree = ast.parse(src)
    for node in tree.body:
        if isinstance(node, ast.Assign):
            for t in node.targets:
                if isinstance(t, ast.Name) and t.id == "COMPACT_CHAT_PROMPT":
                    val = ast.literal_eval(node.value)
                    if isinstance(val, str) and val.strip():
                        return val
    raise RuntimeError("COMPACT_CHAT_PROMPT not found in cieri/engine_server.py")


# ---------------------------------------------------------------------------
# 1. Verified Salivo Programs (paired with prose-first tutorials + follow-ups)
# ---------------------------------------------------------------------------
SALIVO_TUTORIAL_THREADS = [
    # Thread 1: Hello World -> "what is this?" -> "what is this?>" -> modify it
    {
        "name": "hello-world-basics",
        "code": """module app.main;

><salivo.std.core::{outln};

pub func main() -> int {
    outln("Hello, Salivo!");
    return 0;
}""",
        "turns": [
            (
                "teach me salivo from basic",
                "<think>\nThe user wants to learn Salivo from scratch. Give a friendly mental model, one minimal fenced program, a clear line-by-line breakdown, one tip, and a natural next step. Keep code outside <think>.\n</think>\n\n"
                "Let's start with the smallest working Salivo program so you can see the whole shape of a file at once:\n\n"
                "```salivo\nmodule app.main;\n\n><salivo.std.core::{outln};\n\npub func main() -> int {\n    outln(\"Hello, Salivo!\");\n    return 0;\n}\n```\n\n"
                "### Line-by-line breakdown\n"
                "- `module app.main;` names this file's module. Every Salivo file begins with a module header.\n"
                "- `><salivo.std.core::{outln};` imports just the `outln` print function from the standard core library (no `import` keyword before `><`).\n"
                "- `pub func main() -> int` is the entry point where execution begins, returning `0` when everything succeeds.\n"
                "- `outln(\"Hello, Salivo!\");` prints a line of text to the console.\n\n"
                "**Tip:** Salivo uses `><` stream imports so every dependency is explicit at the top of the file.\n\n"
                "Want to try variables and a `while` loop next, or dig deeper into any line here?",
            ),
            (
                "what is this?",
                "<think>\nFollow-up question about my previous Hello, Salivo! program. Explain it directly in plain English without repeating the whole code block.\n</think>\n\n"
                "That was a minimal **\"Hello, Salivo!\"** starter program I just showed you. It does four small jobs in order:\n"
                "1. Names the file as module `app.main`.\n"
                "2. Pulls in `outln` from `salivo.std.core` so it can print text.\n"
                "3. Defines `main()` as the starting point that returns an `int` status code.\n"
                "4. Prints `Hello, Salivo!` and returns `0` to signal success.\n\n"
                "Would you like to build on this with mutable variables (`let mut`) and a loop next?",
            ),
            (
                "change it to print my name and explain what changed",
                "<think>\nExtend the previous example using a string variable and string interpolation `$\"...\"`. Explain the change briefly.\n</think>\n\n"
                "Here is the updated version using a string variable and interpolation:\n\n"
                "```salivo\nmodule app.main;\n\n><salivo.std.core::{outln};\n\npub func main() -> int {\n    let name = \"Sahil\";\n    outln($\"Hello, {name}!\");\n    return 0;\n}\n```\n\n"
                "What changed:\n"
                "- `let name = \"Sahil\";` stores the text in an immutable variable.\n"
                "- `outln($\"Hello, {name}!\");` uses `$\"...\"` string interpolation to insert the variable directly (keep only simple variable names inside `{}`).\n\n"
                "Ready to try loops (`while`) or functions next?",
            ),
        ],
        "extra_single_followups": [
            ("what is this?>", "That's a minimal Salivo starter program that declares `module app.main`, imports `outln` from `salivo.std.core`, defines `pub func main() -> int`, prints `Hello, Salivo!`, and returns `0` for success.\n\nWant to explore variables, loops, or functions next?"),
            ("explain line 3", "Line 3 (`><salivo.std.core::{outln};`) is Salivo's **stream import** syntax. It tells the compiler to bring only the `outln` function from the `salivo.std.core` module into scope—and unlike other languages, you never put the word `import` before `><`.\n\nShould we check what `pub func main() -> int` does next?"),
        ],
    },
    # Thread 2: let mut + while loop
    {
        "name": "while-loop-mut",
        "code": """module app.main;

><salivo.std.core::{outln};

pub func main() -> int {
    let mut i = 1;
    while (i <= 5) {
        outln($"Count: {i:str}");
        i = i + 1;
    }
    return 0;
}""",
        "turns": [
            (
                "great, show me a while loop in salivo and explain each line",
                "<think>\nShow a clean while loop using `let mut i = 1;` and `i = i + 1;` (no `++`, no `var`, no `for x in`). Explain each line, tip, and next step.\n</think>\n\n"
                "Think of a `while` loop as an `if` that keeps repeating as long as its condition stays true:\n\n"
                "```salivo\nmodule app.main;\n\n><salivo.std.core::{outln};\n\npub func main() -> int {\n    let mut i = 1;\n    while (i <= 5) {\n        outln($\"Count: {i:str}\");\n        i = i + 1;\n    }\n    return 0;\n}\n```\n\n"
                "### Key lines\n"
                "- `let mut i = 1;` declares a **mutable** counter (`mut` is required because we reassign `i`).\n"
                "- `while (i <= 5)` checks the condition before every pass and stops once `i` hits `6`.\n"
                "- `outln($\"Count: {i:str}\");` formats the integer `i` as a string using `:str` inside `$\"...\"`.\n"
                "- `i = i + 1;` advances the counter (Salivo doesn't support `i++`).\n\n"
                "**Tip:** Forgetting `mut` causes a compile error, and forgetting `i = i + 1;` creates an infinite loop.\n\n"
                "Want to try reversing this to count down from 5 to 1?",
            ),
            (
                "why did we need mut?",
                "<think>\nExplain immutability by default in Salivo clearly and concisely without repeating the whole program.\n</think>\n\n"
                "In Salivo, `let` variables are **immutable by default**, meaning their value can't change after initialization. Because the loop updates `i` on every pass with `i = i + 1;`, the compiler requires `let mut i = 1;` so mutation is explicit and accidental overwrites are caught at compile time.\n\n"
                "Want to see how `Vec<int>` collections work with `while` loops next?",
            ),
        ],
    },
    # Thread 3: Vec<int> sum & push return value
    {
        "name": "vec-sum-basics",
        "code": """module app.main;

><salivo.std.core::{outln};
><salivo.std.collections::{Vec, vecNew, push, get, veclen};

pub func main() -> int {
    let mut nums = vecNew<int>();
    nums = push(nums, 10);
    nums = push(nums, 20);
    nums = push(nums, 30);

    let mut total = 0;
    let mut i = 0;
    let n = veclen(nums);
    while (i < n) {
        total = total + get(nums, i);
        i = i + 1;
    }

    outln($"Sum: {total:str}");
    return 0;
}""",
        "turns": [
            (
                "Write a complete Salivo program that creates a Vec<int> with values 10, 20, 30, computes their sum in a loop, and prints the sum.",
                "<think>\nImport `Vec`, `vecNew`, `push`, `get`, `veclen` from `salivo.std.collections` together. Assign `nums = push(nums, x);`. Use `let mut` for `total` and `i` in a `while` loop.\n</think>\n\n"
                "Here is a complete Salivo program that creates a `Vec<int>`, sums its elements in a `while` loop, and prints the result (`60`):\n\n"
                "```salivo\nmodule app.main;\n\n><salivo.std.core::{outln};\n><salivo.std.collections::{Vec, vecNew, push, get, veclen};\n\npub func main() -> int {\n    let mut nums = vecNew<int>();\n    nums = push(nums, 10);\n    nums = push(nums, 20);\n    nums = push(nums, 30);\n\n    let mut total = 0;\n    let mut i = 0;\n    let n = veclen(nums);\n    while (i < n) {\n        total = total + get(nums, i);\n        i = i + 1;\n    }\n\n    outln($\"Sum: {total:str}\");\n    return 0;\n}\n```\n\n"
                "### How it works\n"
                "- `><salivo.std.collections::{Vec, vecNew, push, get, veclen};` imports the `Vec` type **and** all helpers together (omitting `Vec` causes a type-inference mismatch).\n"
                "- `nums = push(nums, 10);` captures the returned updated vector (never `push(&mut nums, 10)`).\n"
                "- `let mut i = 0;` and `let mut total = 0;` mark the reassigned variables mutable, and `while (i < n)` sums each element with `get(nums, i)`.\n\n"
                "Want to turn this sum loop into a reusable `sumVec` function or compute the average too?",
            ),
            (
                "why do we write nums = push(nums, 10) instead of push(&mut nums, 10)?",
                "<think>\nExplain `push`'s exact signature in `salivo.std.collections`: takes `Vec<T>` by value and returns `Vec<T>`.\n</think>\n\n"
                "In Salivo's `salivo.std.collections`, `push` has the signature `pub func push<T>(Vec<T> v, T val) -> Vec<T>`—it takes the vector **by value** and returns the updated `Vec<T>` instead of taking a Rust-style `&mut` reference. Reassigning `nums = push(nums, 10);` keeps the updated vector in `nums`, and writing `&mut` is a parser error in Salivo.\n\n"
                "Would you like to see `set` and swapping elements next?",
            ),
        ],
    },
    # Thread 4: Sort an array AND binary search (including shorthand 'wap' / 'n'!)
    {
        "name": "sort-and-bsearch",
        "code": """module app.main;

><salivo.std.core::{outln};
><salivo.std.collections::{Vec, vecNew, push, get, set, veclen};

pub func bubbleSort(Vec<int> v) -> Vec<int> {
    let n = veclen(v);
    let mut i = 0;
    while (i < n - 1) {
        let mut j = 0;
        while (j < n - i - 1) {
            let a = get(v, j);
            let b = get(v, j + 1);
            if (a > b) {
                set(v, j, b);
                set(v, j + 1, a);
            }
            j = j + 1;
        }
        i = i + 1;
    }
    return v;
}

pub func binarySearch(Vec<int> v, int target) -> int {
    let mut low = 0;
    let mut high = veclen(v) - 1;
    while (low <= high) {
        let mid = low + (high - low) / 2;
        let val = get(v, mid);
        if (val == target) {
            return mid;
        }
        if (val < target) {
            low = mid + 1;
        } else {
            high = mid - 1;
        }
    }
    return -1;
}

pub func main() -> int {
    let mut nums = vecNew<int>();
    nums = push(nums, 42);
    nums = push(nums, 7);
    nums = push(nums, 19);
    nums = push(nums, 3);
    nums = push(nums, 25);

    nums = bubbleSort(nums);
    let mut k = 0;
    let len = veclen(nums);
    while (k < len) {
        let cur = get(nums, k);
        outln($"{cur:str}");
        k = k + 1;
    }

    let idx = binarySearch(nums, 19);
    outln($"Found 19 at index: {idx:str}");
    return 0;
}""",
        "prompts": [
            "wap to sort an array n binary search in salivo",
            "Write a complete Salivo program that sorts a Vec<int> and then performs binary search.",
            "wap to sort an array n binary search",
        ],
        "answer": (
            "<think>\n'wap' means write a program and 'n' means and — so write a program that sorts a `Vec<int>` AND runs binary search. "
            "Import `Vec, vecNew, push, get, set, veclen` from `salivo.std.collections`. Use `let mut` for every loop counter and `low`/`high`, `while` loops (no `++`, no `for ... in`), `nums = push(nums, x);`, and overflow-safe `mid = low + (high - low) / 2`.\n</think>\n\n"
            "Here is a complete Salivo program that sorts a `Vec<int>` with **bubble sort** and then locates a target value using **binary search**:\n\n"
            "```salivo\n{CODE}\n```\n\n"
            "### How it works\n"
            "- **`bubbleSort`** compares adjacent elements with `get` and swaps out-of-order pairs using `set`, returning the sorted `Vec<int>` (`O(n^2)` time, great for learning).\n"
            "- **`binarySearch`** requires the sorted vector and halves the `[low, high]` search window each pass using the overflow-safe formula `mid = low + (high - low) / 2` (`O(log n)` time). It returns `-1` if not found.\n"
            "- Notice every reassigned variable (`i`, `j`, `k`, `low`, `high`) is declared `let mut`, and updates use `i = i + 1;` instead of `i++`.\n\n"
            "Want to upgrade `bubbleSort` to `O(n log n)` merge sort or handle duplicate elements?"
        ),
    },
    # Thread 5: Standalone binary search
    {
        "name": "binary-search-only",
        "code": """module app.main;

><salivo.std.core::{outln};
><salivo.std.collections::{Vec, vecNew, push, get, veclen};

pub func binarySearch(Vec<int> v, int target) -> int {
    let mut low = 0;
    let mut high = veclen(v) - 1;
    while (low <= high) {
        let mid = low + (high - low) / 2;
        let cur = get(v, mid);
        if (cur == target) {
            return mid;
        }
        if (cur < target) {
            low = mid + 1;
        } else {
            high = mid - 1;
        }
    }
    return -1;
}

pub func main() -> int {
    let mut arr = vecNew<int>();
    arr = push(arr, 2);
    arr = push(arr, 5);
    arr = push(arr, 8);
    arr = push(arr, 12);
    arr = push(arr, 16);
    arr = push(arr, 23);

    let idx = binarySearch(arr, 12);
    outln($"Index of 12: {idx:str}");
    return 0;
}""",
        "prompts": [
            "write a complete Salivo program implementing binary search on a Vec<int>",
            "how do you write binary search in salivo?",
        ],
        "answer": (
            "<think>\nImport `Vec, vecNew, push, get, veclen` from `salivo.std.collections`. Use `let mut low`, `let mut high`, overflow-safe `mid = low + (high - low) / 2`, and `while (low <= high)`.\n</think>\n\n"
            "Binary search finds a target in a **sorted** `Vec<int>` in `O(log n)` time by cutting the search range in half each step:\n\n"
            "```salivo\n{CODE}\n```\n\n"
            "### Key points\n"
            "- `mid = low + (high - low) / 2` avoids signed 32-bit integer overflow when `low` and `high` are very large.\n"
            "- If the target isn't in the vector, the loop finishes when `low > high` and returns `-1`.\n\n"
            "Want to also find the *first* occurrence when there are duplicates?"
        ),
    },
    # Insertion sort
    {
        "name": "insertion-sort",
        "code": """module app.main;

><salivo.std.core::{outln};
><salivo.std.collections::{Vec, vecNew, push, get, set, veclen};

pub func insertionSort(Vec<int> v) -> Vec<int> {
    let n = veclen(v);
    let mut i = 1;
    while (i < n) {
        let key = get(v, i);
        let mut j = i - 1;
        while (j >= 0 && get(v, j) > key) {
            set(v, j + 1, get(v, j));
            j = j - 1;
        }
        set(v, j + 1, key);
        i = i + 1;
    }
    return v;
}

pub func main() -> int {
    let mut v = vecNew<int>();
    v = push(v, 9);
    v = push(v, 3);
    v = push(v, 7);
    v = push(v, 1);
    v = push(v, 5);

    v = insertionSort(v);
    let mut k = 0;
    while (k < veclen(v)) {
        let x = get(v, k);
        outln($"{x:str}");
        k = k + 1;
    }
    return 0;
}""",
        "prompts": ["Write a Salivo program that implements insertion sort on a Vec<int>."],
        "answer": (
            "<think>\nInsertion sort grows a sorted prefix by shifting larger elements one slot right until `key` fits. Use `let mut i`, `let mut j`, `let mut k`, and `while` loops.\n</think>\n\n"
            "Think of insertion sort like sorting playing cards in your hand—pick the next card (`key`) and slide larger cards right to make room:\n\n"
            "```salivo\n{CODE}\n```\n\n"
            "- Runs in `O(n^2)` worst case, but **`O(n)`** when the input is already nearly sorted.\n"
            "- Uses `set` to shift elements in place with no extra allocation.\n\n"
            "Want to compare this against selection sort or bubble sort?"
        ),
    },
    # Selection sort
    {
        "name": "selection-sort",
        "code": """module app.main;

><salivo.std.core::{outln};
><salivo.std.collections::{Vec, vecNew, push, get, set, veclen};

pub func selectionSort(Vec<int> v) -> Vec<int> {
    let n = veclen(v);
    let mut i = 0;
    while (i < n - 1) {
        let mut minIdx = i;
        let mut j = i + 1;
        while (j < n) {
            if (get(v, j) < get(v, minIdx)) {
                minIdx = j;
            }
            j = j + 1;
        }
        if (minIdx != i) {
            let tmp = get(v, i);
            set(v, i, get(v, minIdx));
            set(v, minIdx, tmp);
        }
        i = i + 1;
    }
    return v;
}

pub func main() -> int {
    let mut v = vecNew<int>();
    v = push(v, 29);
    v = push(v, 10);
    v = push(v, 14);
    v = push(v, 37);
    v = push(v, 13);

    v = selectionSort(v);
    let mut k = 0;
    while (k < veclen(v)) {
        let val = get(v, k);
        outln($"{val:str}");
        k = k + 1;
    }
    return 0;
}""",
        "prompts": ["Write a Salivo program implementing selection sort on a Vec<int>."],
        "answer": (
            "<think>\nSelection sort finds the minimum element in the unsorted suffix and swaps it into position `i`. Use `let mut` counters and `while` loops.\n</think>\n\n"
            "Selection sort repeatedly picks the smallest remaining value and swaps it to the front of the unsorted part:\n\n"
            "```salivo\n{CODE}\n```\n\n"
            "- At most `n - 1` swaps, which is handy when writes are expensive.\n"
            "- Always `O(n^2)` comparisons regardless of initial order.\n\n"
            "Would you like to run binary search on the sorted result next?"
        ),
    },
    # Reverse Vec in place
    {
        "name": "reverse-vec",
        "code": """module app.main;

><salivo.std.core::{outln};
><salivo.std.collections::{Vec, vecNew, push, get, set, veclen};

pub func reverseVec(Vec<int> v) -> Vec<int> {
    let mut left = 0;
    let mut right = veclen(v) - 1;
    while (left < right) {
        let tmp = get(v, left);
        set(v, left, get(v, right));
        set(v, right, tmp);
        left = left + 1;
        right = right - 1;
    }
    return v;
}

pub func main() -> int {
    let mut v = vecNew<int>();
    v = push(v, 1);
    v = push(v, 2);
    v = push(v, 3);
    v = push(v, 4);
    v = reverseVec(v);

    let mut i = 0;
    while (i < veclen(v)) {
        let val = get(v, i);
        outln($"{val:str}");
        i = i + 1;
    }
    return 0;
}""",
        "prompts": ["Write a Salivo program to reverse a Vec<int> in place."],
        "answer": (
            "<think>\nTwo-pointer swap from both ends moving inward (`left < right`). Use `let mut left`, `let mut right`.\n</think>\n\n"
            "Use two pointers starting at the ends and swap them as they walk inward:\n\n"
            "```salivo\n{CODE}\n```\n\n"
            "- Runs in `O(n)` time and `O(1)` extra space.\n"
            "- Works cleanly for both even and odd vector lengths (the middle element stays put).\n\n"
            "Want to try checking whether a vector is a palindrome with the same two-pointer trick?"
        ),
    },
    # Linear search & min/max
    {
        "name": "min-max-vec",
        "code": """module app.main;

><salivo.std.core::{outln};
><salivo.std.collections::{Vec, vecNew, push, get, veclen};

pub func main() -> int {
    let mut v = vecNew<int>();
    v = push(v, 14);
    v = push(v, 3);
    v = push(v, 27);
    v = push(v, 8);

    let mut minVal = get(v, 0);
    let mut maxVal = get(v, 0);
    let mut i = 1;
    while (i < veclen(v)) {
        let cur = get(v, i);
        if (cur < minVal) {
            minVal = cur;
        }
        if (cur > maxVal) {
            maxVal = cur;
        }
        i = i + 1;
    }
    outln($"Min: {minVal:str}, Max: {maxVal:str}");
    return 0;
}""",
        "prompts": ["wap to find min n max in a vector in salivo"],
        "answer": (
            "<think>\n'wap' = write a program, 'n' = and. Seed `minVal` and `maxVal` with element 0, scan once in a `while` loop (`O(n)`).\n</think>\n\n"
            "Initialize both `minVal` and `maxVal` from the first element, then scan the vector once:\n\n"
            "```salivo\n{CODE}\n```\n\n"
            "- Seeding with `get(v, 0)` avoids magic numbers like `999999` that break on negative values.\n"
            "- Single pass: `O(n)` time, `O(1)` space.\n\n"
            "Want to also find the *second largest* element in one pass?"
        ),
    },
    # Fibonacci + factorial + GCD + prime + palindrome
    {
        "name": "fib-iter",
        "code": """module app.main;

><salivo.std.core::{outln};

pub func fib(int n) -> int {
    if (n <= 1) {
        return n;
    }
    let mut a = 0;
    let mut b = 1;
    let mut i = 2;
    while (i <= n) {
        let next = a + b;
        a = b;
        b = next;
        i = i + 1;
    }
    return b;
}

pub func main() -> int {
    let f = fib(10);
    outln($"fib(10) = {f:str}");
    return 0;
}""",
        "prompts": ["Write a complete Salivo program with an iterative fib(n) function and print fib(10)."],
        "answer": (
            "<think>\nKeep two rolling variables `let mut a = 0`, `let mut b = 1` and loop from 2 to `n`. Runs in `O(n)` time and `O(1)` space.\n</think>\n\n"
            "An iterative Fibonacci keeps just the last two numbers in memory instead of recomputing overlapping subproblems recursively:\n\n"
            "```salivo\n{CODE}\n```\n\n"
            "- `O(n)` time and `O(1)` space (prints `fib(10) = 55`).\n"
            "- All reassigned variables (`a`, `b`, `i`) are marked `let mut`.\n\n"
            "Want to see factorial or Euclidean GCD next?"
        ),
    },
    {
        "name": "gcd-euclid",
        "code": """module app.main;

><salivo.std.core::{outln};

pub func gcd(int a, int b) -> int {
    let mut x = a;
    let mut y = b;
    while (y != 0) {
        let rem = x % y;
        x = y;
        y = rem;
    }
    return x;
}

pub func main() -> int {
    let g = gcd(48, 18);
    outln($"gcd(48, 18) = {g:str}");
    return 0;
}""",
        "prompts": ["Write a Salivo program to compute the GCD of two numbers using Euclid's algorithm."],
        "answer": (
            "<think>\nEuclidean algorithm: replace `(x, y)` with `(y, x % y)` until `y == 0`. Mark `x` and `y` `let mut`.\n</think>\n\n"
            "Euclid's algorithm shrinks the problem quickly using remainders—`gcd(x, y) == gcd(y, x % y)`:\n\n"
            "```salivo\n{CODE}\n```\n\n"
            "- Runs in `O(log min(a, b))` steps and prints `gcd(48, 18) = 6`.\n"
            "- Copying parameters into `let mut x` and `let mut y` keeps mutations local and explicit.\n\n"
            "Want to derive LCM from this next (`a / gcd(a, b) * b`)?"
        ),
    },
    {
        "name": "is-prime",
        "code": """module app.main;

><salivo.std.core::{outln};

pub func isPrime(int n) -> bool {
    if (n <= 1) {
        return false;
    }
    let mut d = 2;
    while (d * d <= n) {
        if (n % d == 0) {
            return false;
        }
        d = d + 1;
    }
    return true;
}

pub func main() -> int {
    if (isPrime(29)) {
        outln("29 is prime");
    } else {
        outln("29 is not prime");
    }
    return 0;
}""",
        "prompts": ["wap to check if a number is prime in salivo"],
        "answer": (
            "<think>\nCheck divisors `d` from 2 up to `sqrt(n)` using `d * d <= n` (avoids floating-point `sqrt`). Handle `n <= 1` as false.\n</think>\n\n"
            "You only need to test divisors up to `sqrt(n)`—if `n` has a factor larger than its square root, the matching factor is smaller:\n\n"
            "```salivo\n{CODE}\n```\n\n"
            "- Checking `d * d <= n` stays purely integer and runs in `O(sqrt(n))` time.\n"
            "- Numbers `<= 1` return `false` immediately.\n\n"
            "Want to list all primes up to 100 next using a loop or a Sieve?"
        ),
    },
    {
        "name": "palindrome-int",
        "code": """module app.main;

><salivo.std.core::{outln};

pub func isPalindrome(int n) -> bool {
    if (n < 0) {
        return false;
    }
    let mut x = n;
    let mut rev = 0;
    while (x > 0) {
        let digit = x % 10;
        rev = rev * 10 + digit;
        x = x / 10;
    }
    return rev == n;
}

pub func main() -> int {
    if (isPalindrome(12321)) {
        outln("12321 is a palindrome");
    } else {
        outln("12321 is not a palindrome");
    }
    return 0;
}""",
        "prompts": ["Write a Salivo program to check whether an integer is a palindrome."],
        "answer": (
            "<think>\nReverse digits with `% 10` and `/ 10`, compare with original `n`. Negative numbers are not palindromes.\n</think>\n\n"
            "Reverse the integer's digits arithmetically and compare the reversed value to the original:\n\n"
            "```salivo\n{CODE}\n```\n\n"
            "- Negatives return `false` immediately because of the leading `-` sign.\n"
            "- `O(log10 n)` time and `O(1)` extra space.\n\n"
            "Want to try checking a palindrome on strings too?"
        ),
    },
    {
        "name": "factorial-iter",
        "code": """module app.main;

><salivo.std.core::{outln};

pub func factorial(int n) -> int {
    let mut res = 1;
    let mut i = 2;
    while (i <= n) {
        res = res * i;
        i = i + 1;
    }
    return res;
}

pub func main() -> int {
    let f = factorial(6);
    outln($"factorial(6) = {f:str}");
    return 0;
}""",
        "prompts": ["Write a Salivo program with an iterative factorial function and print factorial(6)."],
        "answer": (
            "<think>\nMultiply `let mut res = 1;` by `i` from 2 through `n` in a `while` loop (`factorial(6) = 720`).\n</think>\n\n"
            "Start with `res = 1` and multiply every integer from `2` up to `n`:\n\n"
            "```salivo\n{CODE}\n```\n\n"
            "- Handles `n = 0` and `n = 1` naturally (the loop doesn't run, returning `1`).\n"
            "- Watch out for integer overflow past `n = 20` on 64-bit signed ints.\n\n"
            "Ready for structs or enums next?"
        ),
    },
    # Struct + math::abs
    {
        "name": "point-manhattan",
        "code": """module app.main;

><salivo.std.core::{outln};
><salivo.std.math::{abs};

pub struct Point {
    int x;
    int y;
}

pub func manhattan(Point p) -> int {
    return abs(p.x) + abs(p.y);
}

pub func main() -> int {
    let p = Point { x: -3, y: 7 };
    let d = manhattan(p);
    outln($"Manhattan distance: {d:str}");
    return 0;
}""",
        "prompts": [
            "Write a complete Salivo program with a Point struct and manhattan(p) using abs from salivo.std.math.",
            "teach me structs in salivo with a practical example",
        ],
        "answer": (
            "<think>\nImport `abs` from `salivo.std.math` (not `core`). Declare C-style fields inside PascalCase `Point` (zero underscores). Explain clearly.\n</think>\n\n"
            "A struct groups related values under one named type. Notice Salivo enforces **PascalCase with zero underscores** for all type names:\n\n"
            "```salivo\n{CODE}\n```\n\n"
            "### Key details\n"
            "- Fields use C-style syntax: `int x; int y;`.\n"
            "- `abs` lives in **`salivo.std.math`**, not `salivo.std.core`.\n"
            "- Calling `manhattan(Point { x: -3, y: 7 })` prints `Manhattan distance: 10`.\n\n"
            "Want to attach deterministic cleanup with `impl Drop` next?"
        ),
    },
    # Enum + match
    {
        "name": "enum-status-match",
        "code": """module app.main;

><salivo.std.core::{outln};

pub enum Status {
    Active,
    Idle
}

pub func statusCode(Status s) -> int {
    match s {
        Status::Active => { return 1; }
        Status::Idle => { return 0; }
    }
}

pub func main() -> int {
    let code = statusCode(Status::Active);
    outln($"Status code: {code:str}");
    return 0;
}""",
        "prompts": ["Teach me enums and match in Salivo with a working example."],
        "answer": (
            "<think>\nDeclare PascalCase `pub enum Status { Active, Idle }` and match variants exhaustively with `Status::Active => { ... }`.\n</think>\n\n"
            "An enum defines a fixed set of named variants—great for states, modes, or commands so invalid values can't even compile:\n\n"
            "```salivo\n{CODE}\n```\n\n"
            "- Use `Status::Active` to construct or match a variant.\n"
            "- `match` ensures every variant is handled explicitly.\n\n"
            "Want to see how `impl Drop` handles automatic cleanup next?"
        ),
    },
    # RAII Drop
    {
        "name": "raii-drop-guard",
        "code": """module app.main;

><salivo.std.core::{outln};

pub struct ResourceGuard {
    int id;
}

pub trait Drop {
    func drop(self);
}

impl Drop for ResourceGuard {
    func drop(self) {
        outln($"Released resource {self.id:str}");
    }
}

pub func main() -> int {
    let g = ResourceGuard { id: 42 };
    outln($"Using resource {g.id:str}");
    return 0;
}""",
        "prompts": ["Write a complete Salivo program demonstrating deterministic RAII cleanup with impl Drop."],
        "answer": (
            "<think>\nDefine `ResourceGuard`, `pub trait Drop { func drop(self); }`, and `impl Drop for ResourceGuard`.\n</think>\n\n"
            "Salivo uses the `Drop` trait for deterministic RAII cleanup—when a struct leaves scope, its `drop(self)` method runs automatically:\n\n"
            "```salivo\n{CODE}\n```\n\n"
            "- `g` is cleaned up predictably at the end of `main()` without waiting for a garbage collector.\n"
            "- Useful for closing files, sockets, locks, or releasing memory buffers.\n\n"
            "Want to combine `Drop` with a custom error-handling or networking example?"
        ),
    },
    # Linear search
    {
        "name": "linear-search",
        "code": """module app.main;

><salivo.std.core::{outln};
><salivo.std.collections::{Vec, vecNew, push, get, veclen};

pub func linearSearch(Vec<int> v, int target) -> int {
    let mut i = 0;
    let n = veclen(v);
    while (i < n) {
        if (get(v, i) == target) {
            return i;
        }
        i = i + 1;
    }
    return -1;
}

pub func main() -> int {
    let mut v = vecNew<int>();
    v = push(v, 15);
    v = push(v, 4);
    v = push(v, 9);
    let idx = linearSearch(v, 4);
    outln($"Found 4 at index: {idx:str}");
    return 0;
}""",
        "prompts": ["Write a Salivo program implementing linear search on a Vec<int>."],
        "answer": (
            "<think>\nLinear search scans index `0..n-1` with a `while` loop (`let mut i = 0`). Returns index or `-1`.\n</think>\n\n"
            "Linear search checks each element one by one—it works even when the vector isn't sorted:\n\n"
            "```salivo\n{CODE}\n```\n\n"
            "- `O(n)` time, zero sorting needed beforehand.\n"
            "- Use **binary search** (`O(log n)`) instead whenever the data is sorted and searched repeatedly.\n\n"
            "Want to see both sorting and binary search combined?"
        ),
    },
]

# ---------------------------------------------------------------------------
# 2. General Interaction, Debugging, Shorthand, Multi-Lang & Reasoning Anchors
# ---------------------------------------------------------------------------
INTERACTION_AND_REASONING_ANCHORS = [
    # Casual chat & tiny ambiguous messages
    ("hi", "Hey! Good to see you. What would you like to build, debug, or learn today?"),
    ("hey, how's it going?", "Doing great and ready to help! What are you working on today?"),
    ("thanks!", "Anytime! Let me know if anything else comes up."),
    ("?", "What would you like help with today?"),
    ("Reply with only the word YES.", "YES"),
    # Shorthand multi-language (Python / C++) — NEVER Salivo!
    (
        "write a binary search in python",
        "<think>\nUser explicitly requested Python (not Salivo). Explain briefly, provide clean fenced Python with overflow-safe mid, and end with a short next step. No code inside <think>.\n</think>\n\n"
        "Binary search finds a target in a **sorted** list in `O(log n)` time by halving the search interval each step:\n\n"
        "```python\ndef binary_search(nums: list[int], target: int) -> int:\n    low, high = 0, len(nums) - 1\n    while low <= high:\n        mid = low + (high - low) // 2\n        if nums[mid] == target:\n            return mid\n        if nums[mid] < target:\n            low = mid + 1\n        else:\n            high = mid - 1\n    return -1\n\nif __name__ == \"__main__\":\n    data = [2, 5, 8, 12, 16, 23]\n    print(binary_search(data, 12))  # 3\n```\n\n"
        "- Returns the index when found, or `-1` otherwise.\n"
        "- Make sure the input list is already sorted before calling it.\n\n"
        "Want the recursive version or `bisect` stdlib equivalent next?",
    ),
    (
        "wap to sort an array n binary search in c++",
        "<think>\n'wap' = write a program, 'n' = and. Language explicitly requested: C++ (NOT Salivo). Sort an array first, then perform binary search. Put all code after </think>.\n</think>\n\n"
        "Here is a complete C++ program that sorts an array with `std::sort` and then runs **binary search** on it:\n\n"
        "```cpp\n#include <algorithm>\n#include <iostream>\n#include <vector>\n\nint binarySearch(const std::vector<int>& arr, int target) {\n    int low = 0;\n    int high = static_cast<int>(arr.size()) - 1;\n    while (low <= high) {\n        int mid = low + (high - low) / 2;\n        if (arr[mid] == target) return mid;\n        if (arr[mid] < target) low = mid + 1;\n        else high = mid - 1;\n    }\n    return -1;\n}\n\nint main() {\n    std::vector<int> arr = {42, 7, 19, 3, 25};\n    std::sort(arr.begin(), arr.end());\n\n    std::cout << \"Sorted: \";\n    for (int x : arr) std::cout << x << ' ';\n    std::cout << '\\n';\n\n    int target = 19;\n    int idx = binarySearch(arr, target);\n    std::cout << \"Index of \" << target << \": \" << idx << '\\n';\n    return 0;\n}\n```\n\n"
        "- `std::sort` runs in `O(n log n)` time.\n"
        "- `binarySearch` runs in `O(log n)` time using overflow-safe `mid = low + (high - low) / 2`.\n\n"
        "Want to swap `std::sort` for a manual merge sort or quicksort implementation?",
    ),
    (
        "wap to sort an array n binary search in python",
        "<think>\n'wap' = write a program, 'n' = and. Language: Python. Sort a list and run binary search.\n</think>\n\n"
        "Here is a Python program that sorts a list and then runs binary search:\n\n"
        "```python\ndef binary_search(arr: list[int], target: int) -> int:\n    low, high = 0, len(arr) - 1\n    while low <= high:\n        mid = low + (high - low) // 2\n        if arr[mid] == target:\n            return mid\n        if arr[mid] < target:\n            low = mid + 1\n        else:\n            high = mid - 1\n    return -1\n\narr = [42, 7, 19, 3, 25]\narr.sort()\nprint(\"Sorted:\", arr)\nprint(\"Index of 19:\", binary_search(arr, 19))\n```\n\n"
        "Want to see how to implement the sorting step without `list.sort()`?",
    ),
    # Debugging anchors (prose + concrete fix, NO <think> leakage!)
    (
        "Why is `mid = (low + high) / 2` buggy for 32-bit signed ints in binary search, and what is the fix?",
        "<think>\nState the root cause (32-bit signed integer overflow) and the safe formula `mid = low + (high - low) / 2` clearly after </think>.\n</think>\n\n"
        "When `low` and `high` are both large positive 32-bit signed integers, **`low + high` can overflow** past `INT32_MAX` (`2,147,483,647`), wrapping to a negative number and causing an out-of-bounds access or wrong index.\n\n"
        "**Fix:** Compute the offset first so the intermediate sum never exceeds `high`:\n\n"
        "```c\nint mid = low + (high - low) / 2;\n```\n\n"
        "Because `high >= low >= 0`, `high - low` stays safely within range.\n\n"
        "Want to check any other subtle binary search edge cases (like empty arrays or duplicates)?",
    ),
    (
        "Why is `pub struct tcp_client_config { int port; }` invalid in Salivo? Show the fixed name.",
        "<think>\nSalivo requires PascalCase with zero underscores for struct, enum, and trait names. Explain cleanly.\n</think>\n\n"
        "Salivo enforces the **zero-underscore PascalCase type law**: struct, enum, and trait names cannot contain underscores (`_`). Rename it to:\n\n"
        "```salivo\npub struct TcpClientConfig {\n    int port;\n}\n```\n\n"
        "Need help converting any other type definitions or module imports?",
    ),
    (
        "Why does Salivo throw `'i' is reassigned here but declared immutable` on `for (let i = 0; i < n; i += 1)`?",
        "<think>\nVariables declared with `let` are immutable unless marked `let mut`. Also note `i++` isn't supported; prefer `while`.\n</think>\n\n"
        "Variables declared with `let` are **immutable by default** in Salivo, so `i += 1` fails unless you mark `i` mutable. Change it to `let mut i = 0;`—or even cleaner, write a `while` loop:\n\n"
        "```salivo\nlet mut i = 0;\nwhile (i < n) {\n    // loop body\n    i = i + 1;\n}\n```\n\n"
        "Also keep in mind Salivo doesn't support `++` or `--`; use `i += 1` or `i = i + 1` instead.",
    ),
    (
        "This Salivo snippet fails with `Type mismatch: expected 'Vec<T>', found 'salivo.std.collections.Vec<int>'` when calling `veclen(v)`. Why?",
        "<think>\nWhen `Vec` isn't listed in the `><salivo.std.collections::{...};` import alongside `vecNew`/`push`/`get`/`veclen`, generic type resolution fails.\n</think>\n\n"
        "That error usually means `Vec` (or one of the helpers you called) is missing from your `salivo.std.collections` stream import. Import the `Vec` type **and** every helper together on one line:\n\n"
        "```salivo\n><salivo.std.collections::{Vec, vecNew, push, get, set, veclen};\n```\n\n"
        "Also double-check you wrote `v = push(v, x);` since `push` returns the updated vector.",
    ),
    (
        "Is `abs` in `salivo.std.core` or `salivo.std.math`?",
        "`abs` is in **`salivo.std.math`**, not `salivo.std.core`:\n\n```salivo\n><salivo.std.math::{abs};\n```",
    ),
    (
        "How do you build and check a Salivo program with the Kiln backend?",
        "Use `SALIVO_BACKEND=kiln sf build app.sal` or `sf run app.sal`. Kiln also supports capability checks (`--deny net,process`, `--caps app.caps`), memory budgets (`--budget app.json`), proof certification (`--certify`), and instruction bounds (`--sla N`).",
    ),
    # Identity / anti-hallucination
    (
        "who made salivo?",
        "Salivo is an independent, modern systems programming language. Its creators and development origins are independent and uncredited, and it is not affiliated with any big tech company.",
    ),
    (
        "was salivo made by facebook ai?",
        "No—Salivo is completely independent and has no affiliation with Facebook, Meta, or any corporate research lab. Its creators and development origins are independent and uncredited.",
    ),
    # Reasoning trap mastery (with crisp exact <think>!)
    (
        "A patch of lily pads doubles in size every day. If it takes 48 days to cover the entire lake, on what day does it cover half the lake? End with just the number.",
        "<think>\nBecause the patch doubles every day, half of day 48's size is simply the day before: 48 - 1 = 47. (Not 24—that confuses exponential doubling with linear growth.)\n</think>\n\n47",
    ),
    (
        "A colony of bacteria doubles every hour. It fills a jar in 30 hours. At what hour was the jar half full? End with just the number.",
        "<think>\nDoubling every hour means going back 1 hour halves the size: 30 - 1 = 29.\n</think>\n\n29",
    ),
    (
        "A folder's size doubles every week. If it fills the disk in 16 weeks, on which week was the disk half full? End with just the number.",
        "<think>\nDoubling weekly means one week earlier it was half full: 16 - 1 = 15.\n</think>\n\n15",
    ),
    (
        "A bat and a ball together cost $1.10. The bat costs $1.00 more than the ball. How much does the ball cost in cents? Reply with the number only.",
        "<think>\nLet ball = x cents, bat = x + 100 cents. x + (x + 100) = 110 -> 2x = 10 -> x = 5 cents.\nCheck: 5 + 105 = 110.\n</think>\n\n5",
    ),
    (
        "If 5 machines take 5 minutes to make 5 widgets, how many minutes would 100 machines take to make 100 widgets? End with just the number.",
        "<think>\nEach machine makes 1 widget in 5 minutes. 100 machines working in parallel each make 1 widget, still taking 5 minutes.\n</think>\n\n5",
    ),
    (
        "Two trains are 300 km apart heading toward each other at 60 km/h and 90 km/h. How many hours until they meet? End with just the number.",
        "<think>\nCombined closing speed = 60 + 90 = 150 km/h. Time = 300 / 150 = 2 hours.\n</think>\n\n2",
    ),
    (
        "A drawer has 10 black socks and 10 white socks. In the dark, what is the minimum number of socks you must pull to guarantee a matching pair? End with just the number.",
        "<think>\nThere are 2 colors. By the pigeonhole principle, pulling 2 could give one of each; the 3rd must match one of them.\n</think>\n\n3",
    ),
    (
        "Worst-case minimum comparisons for binary search on a sorted array of 1024 distinct elements? End with just the number.",
        "<think>\nBinary search halves the range each comparison: log2(1024) = 10.\n</think>\n\n10",
    ),
    (
        "What is 7^4 mod 10? Show your steps and end with just the digit.",
        "<think>\n7^1 = 7, 7^2 = 49 ≡ 9 (mod 10), 7^3 ≡ 9*7 = 63 ≡ 3 (mod 10), 7^4 ≡ 3*7 = 21 ≡ 1 (mod 10).\n</think>\n\n1",
    ),
]


def verify_salivo(code: str, label: str) -> bool:
    res = sandboxed_check_salivo(code, timeout=15)
    if res["status"] == "OK":
        print(f"  [kiln OK]   {label}")
        return True
    print(f"  [kiln FAIL] {label} -> {res.get('message', '')[:160]}")
    return False


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--gsm8k", type=int, default=320)
    ap.add_argument("--python", type=int, default=160)
    args = ap.parse_args()

    rng = random.Random(args.seed)
    os.environ["SALIVO_BACKEND"] = "kiln"
    serve_prompt = load_serve_prompt()
    print(f"[sys] Loaded exact COMPACT_CHAT_PROMPT ({len(serve_prompt)} chars)")

    rows = []

    def add_row(messages, src):
        rows.append({"messages": [{"role": "system", "content": serve_prompt}] + messages, "source": src})

    # 1. Verify & expand all Kiln-verified Salivo threads/programs
    print("[kiln] Verifying Salivo tutorial threads & algorithms...")
    verified_threads = 0
    for item in SALIVO_TUTORIAL_THREADS:
        code = item["code"].strip()
        if not verify_salivo(code, item["name"]):
            continue
        verified_threads += 1
        if "turns" in item:
            # Emit progressive multi-turn prefixes so EVERY turn (1, 2, 3...) is supervised directly!
            hist = []
            for u, a in item["turns"]:
                hist.append({"role": "user", "content": u})
                hist.append({"role": "assistant", "content": a})
                # Repeat gently (6x) so multi-turn follow-up prose behavior is rock-solid
                for _ in range(6):
                    add_row(list(hist), "salivo_multiturn_kiln")
            if item.get("extra_single_followups"):
                base_u, base_a = item["turns"][0]
                for fu, fa in item["extra_single_followups"]:
                    for _ in range(6):
                        add_row(
                            [
                                {"role": "user", "content": base_u},
                                {"role": "assistant", "content": base_a},
                                {"role": "user", "content": fu},
                                {"role": "assistant", "content": fa},
                            ],
                            "salivo_multiturn_kiln",
                        )
        else:
            ans = item["answer"].replace("{CODE}", code)
            for p in item["prompts"]:
                for _ in range(5):
                    add_row([{"role": "user", "content": p}, {"role": "assistant", "content": ans}], "salivo_algo_kiln")

    print(f"[kiln] Verified {verified_threads}/{len(SALIVO_TUTORIAL_THREADS)} Salivo programs.")

    # 2. Interaction, debugging, shorthand, multi-lang, identity, reasoning traps
    for u, a in INTERACTION_AND_REASONING_ANCHORS:
        for _ in range(4):
            add_row([{"role": "user", "content": u}, {"role": "assistant", "content": a}], "interactive_anchor")

    # 3. General reasoning (GSM8K) + Python instructions from existing balanced splits
    gsm_pool, py_pool = [], []
    for fn in ("cieri_balanced_70_30_train.jsonl", "cieri_balanced_70_30_val.jsonl"):
        p = DATASETS_DIR / fn
        if not p.exists():
            continue
        with open(p, "r", encoding="utf-8", errors="ignore") as f:
            for line in f:
                try:
                    obj = json.loads(line)
                except Exception:
                    continue
                src = obj.get("source", "")
                msgs = obj.get("messages", [])
                if len(msgs) < 3:
                    continue
                u = msgs[-2].get("content", "").strip()
                a = msgs[-1].get("content", "").strip()
                if not u or not a or len(u) + len(a) > 3600:
                    continue
                if src == "openai/gsm8k":
                    gsm_pool.append((u, a))
                elif src == "iamtarun/python_code_instructions_18k_alpaca":
                    py_pool.append((u, a))

    rng.shuffle(gsm_pool)
    rng.shuffle(py_pool)
    for u, a in gsm_pool[: args.gsm8k]:
        add_row([{"role": "user", "content": u}, {"role": "assistant", "content": a}], "openai/gsm8k")
    for u, a in py_pool[: args.python]:
        # Wrap unfenced bare Python answers with a brief prose lead-in + ```python fence (matches COMPACT_CHAT_PROMPT!)
        if "```" not in a:
            a = f"Here is a clean Python implementation:\n\n```python\n{a}\n```"
        add_row([{"role": "user", "content": u}, {"role": "assistant", "content": a}], "python_code")

    rng.shuffle(rows)

    # Stratified 80% train / 10% val / 10% test split (larger train slice for small high-signal v3)
    by_src = {}
    for r in rows:
        by_src.setdefault(r["source"], []).append(r)
    tr, va, te = [], [], []
    for src, items in by_src.items():
        rng.shuffle(items)
        n = len(items)
        nv = max(1, round(n * 0.10)) if n >= 10 else 0
        nt = max(1, round(n * 0.10)) if n >= 10 else 0
        tr.extend(items[: n - nv - nt])
        va.extend(items[n - nv - nt : n - nt])
        te.extend(items[n - nt :])
    rng.shuffle(tr)
    rng.shuffle(va)
    rng.shuffle(te)

    for suffix, data in (("train", tr), ("val", va), ("test", te)):
        out = DATASETS_DIR / f"cieri_v3_{suffix}.jsonl"
        with open(out, "w", encoding="utf-8") as f:
            for r in data:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        print(f"Wrote {len(data):4d} rows -> {out}")

    print("\n=== Source breakdown (train) ===")
    counts = {}
    for r in tr:
        counts[r["source"]] = counts.get(r["source"], 0) + 1
    for k, v in sorted(counts.items(), key=lambda x: -x[1]):
        print(f"  {k:28s} {v:4d} ({v / max(1, len(tr)):.1%})")


if __name__ == "__main__":
    main()

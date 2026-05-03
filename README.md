# cap_vec

[![Crates.io](https://img.shields.io/crates/v/cap_vec.svg)](https://crates.io/crates/cap_vec)
[![Docs.rs](https://img.shields.io/docsrs/cap_vec)](https://docs.rs/cap_vec)
[![License](https://img.shields.io/crates/l/cap_vec.svg)](https://github.com/daddinuz/cap_vec/blob/main/LICENSE)

A heap-allocated, fixed-capacity vector for `no_std` environments.

`CapVec<T, N>` stores up to `N` values of type `T` contiguously in a heap
allocation. Unlike `Vec<T>`, its capacity is fixed at compile time and never
grows after construction. Its logical length can still change dynamically from
`0` to `N`.

This is useful when a fixed upper bound is part of the program design, but a
stack-allocated `[T; N]` would be too large or too inflexible.

## Features

- Fixed capacity encoded in the const generic parameter `N`.
- Heap-backed storage, avoiding large stack arrays for large capacities.
- `#![no_std]` compatible on targets that provide `alloc`.
- Lazy allocation for `CapVec::new`; the buffer is allocated on first insertion.
- No reallocations or growth after the fixed backing buffer exists.
- Common vector operations: `push`, `pop`, `insert`, `remove`, `clear`,
  `extend`, and `drain`.
- Slice access through `as_slice`, `as_mut_slice`, and `Deref<Target = [T]>`.
- Front, back, and consuming iteration, including double-ended iterators.

## Allocation Model

`CapVec::new` creates an empty vector without allocating. The backing buffer is
allocated on the first successful `push` or `insert`, or when constructing from
a full array with `CapVec::from([..])`.

The allocation is for exactly `N` elements. Operations such as `clear` remove
the initialized elements but keep the allocation available for later reuse.

`CapVec<T, 0>` is valid and can never hold an element.

## Example

```rust
use cap_vec::CapVec;

let mut values = CapVec::<i32, 4>::new();
assert!(values.is_empty());
assert_eq!(values.capacity(), 4);

values.push(10).unwrap();
values.push(20).unwrap();
values.push(30).unwrap();

assert_eq!(values.as_slice(), &[10, 20, 30]);

values.insert(1, 15).unwrap();
assert_eq!(values.as_slice(), &[10, 15, 20, 30]);

assert_eq!(values.push(40), Err(40));
assert_eq!(values.remove(2), Some(20));
assert_eq!(values.pop(), Some(30));
assert_eq!(values.as_slice(), &[10, 15]);
```

## Draining

`drain` removes a range and returns the removed elements. The source vector is
updated when the iterator is dropped, even if the iterator is only partially
consumed.

```rust
use cap_vec::CapVec;

let mut values = CapVec::from([1, 2, 3, 4]);
let removed: Vec<_> = values.drain(1..3).collect();

assert_eq!(removed, [2, 3]);
assert_eq!(values.as_slice(), &[1, 4]);
```

## Installation

Add `cap_vec` to your `Cargo.toml`:

```bash
cargo add cap_vec
```

or edit `Cargo.toml` manually:

```toml
[dependencies]
cap_vec = "0.2"
```

## Safety and Verification

This crate uses a small amount of unsafe code to manage partially initialized
heap storage.

The test suite covers regular operations, zero-sized types, zero capacity,
iterator behavior, and panic-safety paths for clone, clear, drain, and consuming
iteration. The repository is checked with:

```bash
cargo test
cargo clippy --all-targets -- -D warnings
RUSTDOCFLAGS="-D warnings" cargo doc --no-deps
```

The CI also runs tests under [Miri](https://github.com/rust-lang/miri).

## License

This crate is licensed under the MIT License. See [LICENSE](LICENSE) for details.

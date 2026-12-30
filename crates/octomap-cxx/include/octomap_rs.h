#pragma once
#include <algorithm>
#include <array>
#include <cassert>
#include <cstddef>
#include <cstdint>
#include <initializer_list>
#include <iterator>
#include <new>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <utility>
#if __cplusplus >= 201703L
#include <string_view>
#endif
#if __cplusplus >= 202002L
#include <ranges>
#endif

#ifdef __clang__
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wdollar-in-identifier-extension"
#endif // __clang__

namespace rust {
inline namespace cxxbridge1 {
// #include "rust/cxx.h"

#ifndef CXXBRIDGE1_PANIC
#define CXXBRIDGE1_PANIC
template <typename Exception>
void panic [[noreturn]] (const char *msg);
#endif // CXXBRIDGE1_PANIC

namespace {
template <typename T>
class impl;
} // namespace

class String;

template <typename T>
::std::size_t size_of();
template <typename T>
::std::size_t align_of();

#ifndef CXXBRIDGE1_RUST_STR
#define CXXBRIDGE1_RUST_STR
class Str final {
public:
  Str() noexcept;
  Str(const String &) noexcept;
  Str(const std::string &);
  Str(const char *);
  Str(const char *, std::size_t);

  Str &operator=(const Str &) & noexcept = default;

  explicit operator std::string() const;
#if __cplusplus >= 201703L
  explicit operator std::string_view() const;
#endif

  const char *data() const noexcept;
  std::size_t size() const noexcept;
  std::size_t length() const noexcept;
  bool empty() const noexcept;

  Str(const Str &) noexcept = default;
  ~Str() noexcept = default;

  using iterator = const char *;
  using const_iterator = const char *;
  const_iterator begin() const noexcept;
  const_iterator end() const noexcept;
  const_iterator cbegin() const noexcept;
  const_iterator cend() const noexcept;

  bool operator==(const Str &) const noexcept;
  bool operator!=(const Str &) const noexcept;
  bool operator<(const Str &) const noexcept;
  bool operator<=(const Str &) const noexcept;
  bool operator>(const Str &) const noexcept;
  bool operator>=(const Str &) const noexcept;

  void swap(Str &) noexcept;

private:
  class uninit;
  Str(uninit) noexcept;
  friend impl<Str>;

  std::array<std::uintptr_t, 2> repr;
};
#endif // CXXBRIDGE1_RUST_STR

#ifndef CXXBRIDGE1_RUST_SLICE
#define CXXBRIDGE1_RUST_SLICE
namespace detail {
template <bool>
struct copy_assignable_if {};

template <>
struct copy_assignable_if<false> {
  copy_assignable_if() noexcept = default;
  copy_assignable_if(const copy_assignable_if &) noexcept = default;
  copy_assignable_if &operator=(const copy_assignable_if &) & noexcept = delete;
  copy_assignable_if &operator=(copy_assignable_if &&) & noexcept = default;
};
} // namespace detail

template <typename T>
class Slice final
    : private detail::copy_assignable_if<std::is_const<T>::value> {
public:
  using value_type = T;

  Slice() noexcept;
  Slice(T *, std::size_t count) noexcept;

  template <typename C>
  explicit Slice(C &c) : Slice(c.data(), c.size()) {}

  Slice &operator=(const Slice<T> &) & noexcept = default;
  Slice &operator=(Slice<T> &&) & noexcept = default;

  T *data() const noexcept;
  std::size_t size() const noexcept;
  std::size_t length() const noexcept;
  bool empty() const noexcept;

  T &operator[](std::size_t n) const noexcept;
  T &at(std::size_t n) const;
  T &front() const noexcept;
  T &back() const noexcept;

  Slice(const Slice<T> &) noexcept = default;
  ~Slice() noexcept = default;

  class iterator;
  iterator begin() const noexcept;
  iterator end() const noexcept;

  void swap(Slice &) noexcept;

private:
  class uninit;
  Slice(uninit) noexcept;
  friend impl<Slice>;
  friend void sliceInit(void *, const void *, std::size_t) noexcept;
  friend void *slicePtr(const void *) noexcept;
  friend std::size_t sliceLen(const void *) noexcept;

  std::array<std::uintptr_t, 2> repr;
};

#ifdef __cpp_deduction_guides
template <typename C>
explicit Slice(C &c)
    -> Slice<std::remove_reference_t<decltype(*std::declval<C>().data())>>;
#endif // __cpp_deduction_guides

template <typename T>
class Slice<T>::iterator final {
public:
#if __cplusplus >= 202002L
  using iterator_category = std::contiguous_iterator_tag;
#else
  using iterator_category = std::random_access_iterator_tag;
#endif
  using value_type = T;
  using difference_type = std::ptrdiff_t;
  using pointer = typename std::add_pointer<T>::type;
  using reference = typename std::add_lvalue_reference<T>::type;

  reference operator*() const noexcept;
  pointer operator->() const noexcept;
  reference operator[](difference_type) const noexcept;

  iterator &operator++() noexcept;
  iterator operator++(int) noexcept;
  iterator &operator--() noexcept;
  iterator operator--(int) noexcept;

  iterator &operator+=(difference_type) noexcept;
  iterator &operator-=(difference_type) noexcept;
  iterator operator+(difference_type) const noexcept;
  friend inline iterator operator+(difference_type lhs, iterator rhs) noexcept {
    return rhs + lhs;
  }
  iterator operator-(difference_type) const noexcept;
  difference_type operator-(const iterator &) const noexcept;

  bool operator==(const iterator &) const noexcept;
  bool operator!=(const iterator &) const noexcept;
  bool operator<(const iterator &) const noexcept;
  bool operator<=(const iterator &) const noexcept;
  bool operator>(const iterator &) const noexcept;
  bool operator>=(const iterator &) const noexcept;

private:
  friend class Slice;
  void *pos;
  std::size_t stride;
};

template <typename T>
Slice<T>::Slice() noexcept {
  sliceInit(this, reinterpret_cast<void *>(align_of<T>()), 0);
}

template <typename T>
Slice<T>::Slice(T *s, std::size_t count) noexcept {
  assert(s != nullptr || count == 0);
  sliceInit(this,
            s == nullptr && count == 0
                ? reinterpret_cast<void *>(align_of<T>())
                : const_cast<typename std::remove_const<T>::type *>(s),
            count);
}

template <typename T>
T *Slice<T>::data() const noexcept {
  return reinterpret_cast<T *>(slicePtr(this));
}

template <typename T>
std::size_t Slice<T>::size() const noexcept {
  return sliceLen(this);
}

template <typename T>
std::size_t Slice<T>::length() const noexcept {
  return this->size();
}

template <typename T>
bool Slice<T>::empty() const noexcept {
  return this->size() == 0;
}

template <typename T>
T &Slice<T>::operator[](std::size_t n) const noexcept {
  assert(n < this->size());
  auto ptr = static_cast<char *>(slicePtr(this)) + size_of<T>() * n;
  return *reinterpret_cast<T *>(ptr);
}

template <typename T>
T &Slice<T>::at(std::size_t n) const {
  if (n >= this->size()) {
    panic<std::out_of_range>("rust::Slice index out of range");
  }
  return (*this)[n];
}

template <typename T>
T &Slice<T>::front() const noexcept {
  assert(!this->empty());
  return (*this)[0];
}

template <typename T>
T &Slice<T>::back() const noexcept {
  assert(!this->empty());
  return (*this)[this->size() - 1];
}

template <typename T>
typename Slice<T>::iterator::reference
Slice<T>::iterator::operator*() const noexcept {
  return *static_cast<T *>(this->pos);
}

template <typename T>
typename Slice<T>::iterator::pointer
Slice<T>::iterator::operator->() const noexcept {
  return static_cast<T *>(this->pos);
}

template <typename T>
typename Slice<T>::iterator::reference Slice<T>::iterator::operator[](
    typename Slice<T>::iterator::difference_type n) const noexcept {
  auto ptr = static_cast<char *>(this->pos) + this->stride * n;
  return *reinterpret_cast<T *>(ptr);
}

template <typename T>
typename Slice<T>::iterator &Slice<T>::iterator::operator++() noexcept {
  this->pos = static_cast<char *>(this->pos) + this->stride;
  return *this;
}

template <typename T>
typename Slice<T>::iterator Slice<T>::iterator::operator++(int) noexcept {
  auto ret = iterator(*this);
  this->pos = static_cast<char *>(this->pos) + this->stride;
  return ret;
}

template <typename T>
typename Slice<T>::iterator &Slice<T>::iterator::operator--() noexcept {
  this->pos = static_cast<char *>(this->pos) - this->stride;
  return *this;
}

template <typename T>
typename Slice<T>::iterator Slice<T>::iterator::operator--(int) noexcept {
  auto ret = iterator(*this);
  this->pos = static_cast<char *>(this->pos) - this->stride;
  return ret;
}

template <typename T>
typename Slice<T>::iterator &Slice<T>::iterator::operator+=(
    typename Slice<T>::iterator::difference_type n) noexcept {
  this->pos = static_cast<char *>(this->pos) + this->stride * n;
  return *this;
}

template <typename T>
typename Slice<T>::iterator &Slice<T>::iterator::operator-=(
    typename Slice<T>::iterator::difference_type n) noexcept {
  this->pos = static_cast<char *>(this->pos) - this->stride * n;
  return *this;
}

template <typename T>
typename Slice<T>::iterator Slice<T>::iterator::operator+(
    typename Slice<T>::iterator::difference_type n) const noexcept {
  auto ret = iterator(*this);
  ret.pos = static_cast<char *>(this->pos) + this->stride * n;
  return ret;
}

template <typename T>
typename Slice<T>::iterator Slice<T>::iterator::operator-(
    typename Slice<T>::iterator::difference_type n) const noexcept {
  auto ret = iterator(*this);
  ret.pos = static_cast<char *>(this->pos) - this->stride * n;
  return ret;
}

template <typename T>
typename Slice<T>::iterator::difference_type
Slice<T>::iterator::operator-(const iterator &other) const noexcept {
  auto diff = std::distance(static_cast<char *>(other.pos),
                            static_cast<char *>(this->pos));
  return diff / static_cast<typename Slice<T>::iterator::difference_type>(
                    this->stride);
}

template <typename T>
bool Slice<T>::iterator::operator==(const iterator &other) const noexcept {
  return this->pos == other.pos;
}

template <typename T>
bool Slice<T>::iterator::operator!=(const iterator &other) const noexcept {
  return this->pos != other.pos;
}

template <typename T>
bool Slice<T>::iterator::operator<(const iterator &other) const noexcept {
  return this->pos < other.pos;
}

template <typename T>
bool Slice<T>::iterator::operator<=(const iterator &other) const noexcept {
  return this->pos <= other.pos;
}

template <typename T>
bool Slice<T>::iterator::operator>(const iterator &other) const noexcept {
  return this->pos > other.pos;
}

template <typename T>
bool Slice<T>::iterator::operator>=(const iterator &other) const noexcept {
  return this->pos >= other.pos;
}

template <typename T>
typename Slice<T>::iterator Slice<T>::begin() const noexcept {
  iterator it;
  it.pos = slicePtr(this);
  it.stride = size_of<T>();
  return it;
}

template <typename T>
typename Slice<T>::iterator Slice<T>::end() const noexcept {
  iterator it = this->begin();
  it.pos = static_cast<char *>(it.pos) + it.stride * this->size();
  return it;
}

template <typename T>
void Slice<T>::swap(Slice &rhs) noexcept {
  std::swap(*this, rhs);
}
#endif // CXXBRIDGE1_RUST_SLICE

#ifndef CXXBRIDGE1_RUST_BOX
#define CXXBRIDGE1_RUST_BOX
template <typename T>
class Box final {
public:
  using element_type = T;
  using const_pointer =
      typename std::add_pointer<typename std::add_const<T>::type>::type;
  using pointer = typename std::add_pointer<T>::type;

  Box() = delete;
  Box(Box &&) noexcept;
  ~Box() noexcept;

  explicit Box(const T &);
  explicit Box(T &&);

  Box &operator=(Box &&) & noexcept;

  const T *operator->() const noexcept;
  const T &operator*() const noexcept;
  T *operator->() noexcept;
  T &operator*() noexcept;

  template <typename... Fields>
  static Box in_place(Fields &&...);

  void swap(Box &) noexcept;

  static Box from_raw(T *) noexcept;

  T *into_raw() noexcept;

  /* Deprecated */ using value_type = element_type;

private:
  class uninit;
  class allocation;
  Box(uninit) noexcept;
  void drop() noexcept;

  friend void swap(Box &lhs, Box &rhs) noexcept { lhs.swap(rhs); }

  T *ptr;
};

template <typename T>
class Box<T>::uninit {};

template <typename T>
class Box<T>::allocation {
  static T *alloc() noexcept;
  static void dealloc(T *) noexcept;

public:
  allocation() noexcept : ptr(alloc()) {}
  ~allocation() noexcept {
    if (this->ptr) {
      dealloc(this->ptr);
    }
  }
  T *ptr;
};

template <typename T>
Box<T>::Box(Box &&other) noexcept : ptr(other.ptr) {
  other.ptr = nullptr;
}

template <typename T>
Box<T>::Box(const T &val) {
  allocation alloc;
  ::new (alloc.ptr) T(val);
  this->ptr = alloc.ptr;
  alloc.ptr = nullptr;
}

template <typename T>
Box<T>::Box(T &&val) {
  allocation alloc;
  ::new (alloc.ptr) T(std::move(val));
  this->ptr = alloc.ptr;
  alloc.ptr = nullptr;
}

template <typename T>
Box<T>::~Box() noexcept {
  if (this->ptr) {
    this->drop();
  }
}

template <typename T>
Box<T> &Box<T>::operator=(Box &&other) & noexcept {
  if (this->ptr) {
    this->drop();
  }
  this->ptr = other.ptr;
  other.ptr = nullptr;
  return *this;
}

template <typename T>
const T *Box<T>::operator->() const noexcept {
  return this->ptr;
}

template <typename T>
const T &Box<T>::operator*() const noexcept {
  return *this->ptr;
}

template <typename T>
T *Box<T>::operator->() noexcept {
  return this->ptr;
}

template <typename T>
T &Box<T>::operator*() noexcept {
  return *this->ptr;
}

template <typename T>
template <typename... Fields>
Box<T> Box<T>::in_place(Fields &&...fields) {
  allocation alloc;
  auto ptr = alloc.ptr;
  ::new (ptr) T{std::forward<Fields>(fields)...};
  alloc.ptr = nullptr;
  return from_raw(ptr);
}

template <typename T>
void Box<T>::swap(Box &rhs) noexcept {
  using std::swap;
  swap(this->ptr, rhs.ptr);
}

template <typename T>
Box<T> Box<T>::from_raw(T *raw) noexcept {
  Box box = uninit{};
  box.ptr = raw;
  return box;
}

template <typename T>
T *Box<T>::into_raw() noexcept {
  T *raw = this->ptr;
  this->ptr = nullptr;
  return raw;
}

template <typename T>
Box<T>::Box(uninit) noexcept {}
#endif // CXXBRIDGE1_RUST_BOX

#ifndef CXXBRIDGE1_RUST_BITCOPY_T
#define CXXBRIDGE1_RUST_BITCOPY_T
struct unsafe_bitcopy_t final {
  explicit unsafe_bitcopy_t() = default;
};
#endif // CXXBRIDGE1_RUST_BITCOPY_T

#ifndef CXXBRIDGE1_RUST_VEC
#define CXXBRIDGE1_RUST_VEC
template <typename T>
class Vec final {
public:
  using value_type = T;

  Vec() noexcept;
  Vec(std::initializer_list<T>);
  Vec(const Vec &);
  Vec(Vec &&) noexcept;
  ~Vec() noexcept;

  Vec &operator=(Vec &&) & noexcept;
  Vec &operator=(const Vec &) &;

  std::size_t size() const noexcept;
  bool empty() const noexcept;
  const T *data() const noexcept;
  T *data() noexcept;
  std::size_t capacity() const noexcept;

  const T &operator[](std::size_t n) const noexcept;
  const T &at(std::size_t n) const;
  const T &front() const noexcept;
  const T &back() const noexcept;

  T &operator[](std::size_t n) noexcept;
  T &at(std::size_t n);
  T &front() noexcept;
  T &back() noexcept;

  void reserve(std::size_t new_cap);
  void push_back(const T &value);
  void push_back(T &&value);
  template <typename... Args>
  void emplace_back(Args &&...args);
  void truncate(std::size_t len);
  void clear();

  using iterator = typename Slice<T>::iterator;
  iterator begin() noexcept;
  iterator end() noexcept;

  using const_iterator = typename Slice<const T>::iterator;
  const_iterator begin() const noexcept;
  const_iterator end() const noexcept;
  const_iterator cbegin() const noexcept;
  const_iterator cend() const noexcept;

  void swap(Vec &) noexcept;

  Vec(unsafe_bitcopy_t, const Vec &) noexcept;

private:
  void reserve_total(std::size_t new_cap) noexcept;
  void set_len(std::size_t len) noexcept;
  void drop() noexcept;

  friend void swap(Vec &lhs, Vec &rhs) noexcept { lhs.swap(rhs); }

  std::array<std::uintptr_t, 3> repr;
};

template <typename T>
Vec<T>::Vec(std::initializer_list<T> init) : Vec{} {
  this->reserve_total(init.size());
  std::move(init.begin(), init.end(), std::back_inserter(*this));
}

template <typename T>
Vec<T>::Vec(const Vec &other) : Vec() {
  this->reserve_total(other.size());
  std::copy(other.begin(), other.end(), std::back_inserter(*this));
}

template <typename T>
Vec<T>::Vec(Vec &&other) noexcept : repr(other.repr) {
  new (&other) Vec();
}

template <typename T>
Vec<T>::~Vec() noexcept {
  this->drop();
}

template <typename T>
Vec<T> &Vec<T>::operator=(Vec &&other) & noexcept {
  this->drop();
  this->repr = other.repr;
  new (&other) Vec();
  return *this;
}

template <typename T>
Vec<T> &Vec<T>::operator=(const Vec &other) & {
  if (this != &other) {
    this->drop();
    new (this) Vec(other);
  }
  return *this;
}

template <typename T>
bool Vec<T>::empty() const noexcept {
  return this->size() == 0;
}

template <typename T>
const T &Vec<T>::operator[](std::size_t n) const noexcept {
  assert(n < this->size());
  auto data = reinterpret_cast<const char *>(this->data());
  return *reinterpret_cast<const T *>(data + n * size_of<T>());
}

template <typename T>
const T &Vec<T>::at(std::size_t n) const {
  if (n >= this->size()) {
    panic<std::out_of_range>("rust::Vec index out of range");
  }
  return (*this)[n];
}

template <typename T>
const T &Vec<T>::front() const noexcept {
  assert(!this->empty());
  return (*this)[0];
}

template <typename T>
const T &Vec<T>::back() const noexcept {
  assert(!this->empty());
  return (*this)[this->size() - 1];
}

template <typename T>
T &Vec<T>::operator[](std::size_t n) noexcept {
  assert(n < this->size());
  auto data = reinterpret_cast<char *>(this->data());
  return *reinterpret_cast<T *>(data + n * size_of<T>());
}

template <typename T>
T &Vec<T>::at(std::size_t n) {
  if (n >= this->size()) {
    panic<std::out_of_range>("rust::Vec index out of range");
  }
  return (*this)[n];
}

template <typename T>
T &Vec<T>::front() noexcept {
  assert(!this->empty());
  return (*this)[0];
}

template <typename T>
T &Vec<T>::back() noexcept {
  assert(!this->empty());
  return (*this)[this->size() - 1];
}

template <typename T>
void Vec<T>::reserve(std::size_t new_cap) {
  this->reserve_total(new_cap);
}

template <typename T>
void Vec<T>::push_back(const T &value) {
  this->emplace_back(value);
}

template <typename T>
void Vec<T>::push_back(T &&value) {
  this->emplace_back(std::move(value));
}

template <typename T>
template <typename... Args>
void Vec<T>::emplace_back(Args &&...args) {
  auto size = this->size();
  this->reserve_total(size + 1);
  ::new (reinterpret_cast<T *>(reinterpret_cast<char *>(this->data()) +
                               size * size_of<T>()))
      T(std::forward<Args>(args)...);
  this->set_len(size + 1);
}

template <typename T>
void Vec<T>::clear() {
  this->truncate(0);
}

template <typename T>
typename Vec<T>::iterator Vec<T>::begin() noexcept {
  return Slice<T>(this->data(), this->size()).begin();
}

template <typename T>
typename Vec<T>::iterator Vec<T>::end() noexcept {
  return Slice<T>(this->data(), this->size()).end();
}

template <typename T>
typename Vec<T>::const_iterator Vec<T>::begin() const noexcept {
  return this->cbegin();
}

template <typename T>
typename Vec<T>::const_iterator Vec<T>::end() const noexcept {
  return this->cend();
}

template <typename T>
typename Vec<T>::const_iterator Vec<T>::cbegin() const noexcept {
  return Slice<const T>(this->data(), this->size()).begin();
}

template <typename T>
typename Vec<T>::const_iterator Vec<T>::cend() const noexcept {
  return Slice<const T>(this->data(), this->size()).end();
}

template <typename T>
void Vec<T>::swap(Vec &rhs) noexcept {
  using std::swap;
  swap(this->repr, rhs.repr);
}

template <typename T>
Vec<T>::Vec(unsafe_bitcopy_t, const Vec &bits) noexcept : repr(bits.repr) {}
#endif // CXXBRIDGE1_RUST_VEC

#ifndef CXXBRIDGE1_RUST_OPAQUE
#define CXXBRIDGE1_RUST_OPAQUE
class Opaque {
public:
  Opaque() = delete;
  Opaque(const Opaque &) = delete;
  ~Opaque() = delete;
};
#endif // CXXBRIDGE1_RUST_OPAQUE

#ifndef CXXBRIDGE1_IS_COMPLETE
#define CXXBRIDGE1_IS_COMPLETE
namespace detail {
namespace {
template <typename T, typename = std::size_t>
struct is_complete : std::false_type {};
template <typename T>
struct is_complete<T, decltype(sizeof(T))> : std::true_type {};
} // namespace
} // namespace detail
#endif // CXXBRIDGE1_IS_COMPLETE

#ifndef CXXBRIDGE1_LAYOUT
#define CXXBRIDGE1_LAYOUT
class layout {
  template <typename T>
  friend std::size_t size_of();
  template <typename T>
  friend std::size_t align_of();
  template <typename T>
  static typename std::enable_if<std::is_base_of<Opaque, T>::value,
                                 std::size_t>::type
  do_size_of() {
    return T::layout::size();
  }
  template <typename T>
  static typename std::enable_if<!std::is_base_of<Opaque, T>::value,
                                 std::size_t>::type
  do_size_of() {
    return sizeof(T);
  }
  template <typename T>
  static
      typename std::enable_if<detail::is_complete<T>::value, std::size_t>::type
      size_of() {
    return do_size_of<T>();
  }
  template <typename T>
  static typename std::enable_if<std::is_base_of<Opaque, T>::value,
                                 std::size_t>::type
  do_align_of() {
    return T::layout::align();
  }
  template <typename T>
  static typename std::enable_if<!std::is_base_of<Opaque, T>::value,
                                 std::size_t>::type
  do_align_of() {
    return alignof(T);
  }
  template <typename T>
  static
      typename std::enable_if<detail::is_complete<T>::value, std::size_t>::type
      align_of() {
    return do_align_of<T>();
  }
};

template <typename T>
std::size_t size_of() {
  return layout::size_of<T>();
}

template <typename T>
std::size_t align_of() {
  return layout::align_of<T>();
}
#endif // CXXBRIDGE1_LAYOUT
} // namespace cxxbridge1
} // namespace rust

#if __cplusplus >= 201402L
#define CXX_DEFAULT_VALUE(value) = value
#else
#define CXX_DEFAULT_VALUE(value)
#endif

namespace octomap_rs {
  struct LeafInfo;
  struct LeafKey;
  struct LayerRequest;
  struct NodeKey;
  struct MapLayers;
  struct ChangedKey;
  struct OcTreeRs;
  struct ColorOcTreeRs;
  struct EsdfGridRs;
  struct OcTreeStampedRs;
}

namespace octomap_rs {
#ifndef CXXBRIDGE1_STRUCT_octomap_rs$LeafInfo
#define CXXBRIDGE1_STRUCT_octomap_rs$LeafInfo
// Leaf voxel descriptor returned by `collect_leaves` / `collect_leaves_bbx` for C++ iterators.
struct LeafInfo final {
  float x CXX_DEFAULT_VALUE(0);
  float y CXX_DEFAULT_VALUE(0);
  float z CXX_DEFAULT_VALUE(0);
  float size CXX_DEFAULT_VALUE(0);
  float log_odds CXX_DEFAULT_VALUE(0);
  ::std::uint8_t depth CXX_DEFAULT_VALUE(0);

  using IsRelocatable = ::std::true_type;
};
#endif // CXXBRIDGE1_STRUCT_octomap_rs$LeafInfo

#ifndef CXXBRIDGE1_STRUCT_octomap_rs$LeafKey
#define CXXBRIDGE1_STRUCT_octomap_rs$LeafKey
// A leaf (or a node at the requested depth) as `(center key, depth, log-odds)`.
// `extra` holds `0x00RRGGBB` for color trees and the timestamp for stamped trees.
struct LeafKey final {
  ::std::array<::std::uint16_t, 3> key;
  ::std::uint8_t depth CXX_DEFAULT_VALUE(0);
  float log_odds CXX_DEFAULT_VALUE(0);
  ::std::uint32_t extra CXX_DEFAULT_VALUE(0);

  using IsRelocatable = ::std::true_type;
};
#endif // CXXBRIDGE1_STRUCT_octomap_rs$LeafKey

#ifndef CXXBRIDGE1_STRUCT_octomap_rs$LayerRequest
#define CXXBRIDGE1_STRUCT_octomap_rs$LayerRequest
// See `octomap_core::LayerRequest`.
struct LayerRequest final {
  ::std::uint8_t max_depth CXX_DEFAULT_VALUE(0);
  double min_z CXX_DEFAULT_VALUE(0);
  double max_z CXX_DEFAULT_VALUE(0);
  bool occupied CXX_DEFAULT_VALUE(false);
  bool free CXX_DEFAULT_VALUE(false);
  ::std::array<::std::uint16_t, 2> grid_min;
  ::std::size_t grid_width CXX_DEFAULT_VALUE(0);
  ::std::size_t grid_height CXX_DEFAULT_VALUE(0);

  using IsRelocatable = ::std::true_type;
};
#endif // CXXBRIDGE1_STRUCT_octomap_rs$LayerRequest

#ifndef CXXBRIDGE1_STRUCT_octomap_rs$NodeKey
#define CXXBRIDGE1_STRUCT_octomap_rs$NodeKey
// Center key and depth of a voxel.
struct NodeKey final {
  ::std::array<::std::uint16_t, 3> key;
  ::std::uint8_t depth CXX_DEFAULT_VALUE(0);

  using IsRelocatable = ::std::true_type;
};
#endif // CXXBRIDGE1_STRUCT_octomap_rs$NodeKey

#ifndef CXXBRIDGE1_STRUCT_octomap_rs$MapLayers
#define CXXBRIDGE1_STRUCT_octomap_rs$MapLayers
// See `octomap_core::MapLayers`.
struct MapLayers final {
  ::rust::Vec<::octomap_rs::NodeKey> occupied;
  ::rust::Vec<::octomap_rs::NodeKey> free;
  ::rust::Vec<::std::int8_t> grid;

  using IsRelocatable = ::std::true_type;
};
#endif // CXXBRIDGE1_STRUCT_octomap_rs$MapLayers

#ifndef CXXBRIDGE1_STRUCT_octomap_rs$ChangedKey
#define CXXBRIDGE1_STRUCT_octomap_rs$ChangedKey
// One change-detection record: a finest-level voxel key and whether the voxel was newly created.
struct ChangedKey final {
  ::std::array<::std::uint16_t, 3> key;
  bool created CXX_DEFAULT_VALUE(false);

  using IsRelocatable = ::std::true_type;
};
#endif // CXXBRIDGE1_STRUCT_octomap_rs$ChangedKey

#ifndef CXXBRIDGE1_STRUCT_octomap_rs$OcTreeRs
#define CXXBRIDGE1_STRUCT_octomap_rs$OcTreeRs
struct OcTreeRs final : public ::rust::Opaque {
  // Inserts a flat `[x0, y0, z0, x1, y1, z1, ...]` point cloud from `(ox, oy, oz)`.
  void insert_point_cloud(::rust::Slice<float const> xyz, float ox, float oy, float oz, double max_range, bool lazy_eval, bool discretize) noexcept;

  // Inserts a single ray from `(ox, oy, oz)` to `(ex, ey, ez)`.
  bool insert_ray(float ox, float oy, float oz, float ex, float ey, float ez, double max_range, bool lazy_eval) noexcept;

  // Updates a single voxel at metric coordinate `(x, y, z)`.
  bool update_node(float x, float y, float z, bool occupied, bool lazy_eval) noexcept;

  // Searches for the voxel at `(x, y, z)`, writing its log-odds to `out_log_odds`.
  bool search(float x, float y, float z, float &out_log_odds) const noexcept;

  // Returns `true` if `(x, y, z)` exists and is occupied.
  bool is_occupied(float x, float y, float z) const noexcept;

  // Casts a ray from `(ox, oy, oz)` along `(dx, dy, dz)`, writing the hit center to `out_hit`.
  bool cast_ray(float ox, float oy, float oz, float dx, float dy, float dz, bool ignore_unknown, double max_range, ::std::array<float, 3> &out_hit) const noexcept;

  // Losslessly prunes sibling octets with identical leaf states.
  void prune() noexcept;

  // Expands all pruned nodes down to maximum depth `16`.
  void expand() noexcept;

  // Recomputes internal node max-occupancy values.
  void update_inner_occupancy() noexcept;

  // Clears all nodes from the octree.
  void clear() noexcept;

  // Writes the octree to an upstream-compatible `.bt` binary file.
  void write_bt_file(::rust::Str path);

  // Writes the full-probability octree to an upstream-compatible `.ot` file.
  void write_ot_file(::rust::Str path) const;

  // Encodes raw binary `.bt` payload compatible with ROS 2 `octomap_msgs/msg/Octomap.data` (`binary = true`).
  ::rust::Vec<::std::uint8_t> to_ros_msg_binary() const noexcept;

  // Encodes raw full-probability `.ot` payload compatible with ROS 2 `octomap_msgs/msg/Octomap.data` (`binary = false`).
  ::rust::Vec<::std::uint8_t> to_ros_msg_full() const noexcept;

  // Returns total number of allocated nodes (internal + leaves).
  ::std::size_t size() const noexcept;

  // Returns the number of leaf nodes.
  ::std::size_t num_leaf_nodes() const noexcept;

  // Returns the voxel resolution in meters.
  double resolution() const noexcept;

  // Returns approximate heap memory usage in bytes.
  ::std::size_t memory_usage() const noexcept;

  // Enables or disables incremental change detection.
  void enable_change_detection(bool enable) noexcept;

  // Returns the number of changed keys recorded since the last reset.
  ::std::size_t num_changed_keys() const noexcept;

  // Returns whether change detection is enabled.
  bool is_change_detection_enabled() const noexcept;

  // Returns all changed keys recorded since the last reset (unordered).
  ::rust::Vec<::octomap_rs::ChangedKey> collect_changed_keys() const noexcept;

  // Clears all recorded changed keys.
  void reset_change_detection() noexcept;

  // Computes an exact parallel 3D Euclidean Distance Field over `[min, max]`.
  ::rust::Box<::octomap_rs::EsdfGridRs> compute_esdf_bbx(::std::array<float, 3> min_xyz, ::std::array<float, 3> max_xyz, float max_dist, bool unknown_as_occupied) const noexcept;

  // Computes an exact parallel **signed** 3D Euclidean Distance Field over `[min, max]`.
  ::rust::Box<::octomap_rs::EsdfGridRs> compute_esdf_signed_bbx(::std::array<float, 3> min_xyz, ::std::array<float, 3> max_xyz, float max_dist, bool unknown_as_occupied) const noexcept;

  // Projects `[z_min, z_max]` over `[min_xy, max_xy]` into ROS 2 `nav_msgs/OccupancyGrid` bytes (`-1/0/100`).
  ::rust::Vec<::std::int8_t> to_occupancy_grid_2d(float z_min, float z_max, ::std::array<float, 2> min_xy, ::std::array<float, 2> max_xy, ::std::size_t &out_width, ::std::size_t &out_height, double &out_origin_x, double &out_origin_y) const noexcept;

  // Sensor model probability parameters.
  void set_occupancy_thres(double prob) noexcept;

  double get_occupancy_thres() const noexcept;
  void set_prob_hit(double prob) noexcept;
  double get_prob_hit() const noexcept;
  void set_prob_miss(double prob) noexcept;
  double get_prob_miss() const noexcept;
  void set_clamping_thres_min(double prob) noexcept;
  double get_clamping_thres_min() const noexcept;
  void set_clamping_thres_max(double prob) noexcept;
  double get_clamping_thres_max() const noexcept;

  // Workspace BBX clipping limits.
  void use_bbx_limit(bool enable) noexcept;

  bool bbx_set() const noexcept;
  bool set_bbx_min(::std::array<float, 3> min_xyz) noexcept;
  bool set_bbx_max(::std::array<float, 3> max_xyz) noexcept;
  ::std::array<float, 3> get_bbx_min() const noexcept;
  ::std::array<float, 3> get_bbx_max() const noexcept;
  bool in_bbx(float x, float y, float z) const noexcept;

  // Metric bounding box of all allocated leaves.
  bool get_metric_bounds(::std::array<float, 3> &out_min, ::std::array<float, 3> &out_max) const noexcept;

  // Additional voxel update/delete/maintenance methods.
  bool update_node_log_odds(float x, float y, float z, float log_odds_update, bool lazy_eval) noexcept;

  bool set_node_value(float x, float y, float z, float log_odds_value, bool lazy_eval) noexcept;
  bool delete_node(float x, float y, float z) noexcept;
  void to_max_likelihood() noexcept;

  // Inserts rays individually without per-scan free-cell deduplication.
  void insert_point_cloud_rays(::rust::Slice<float const> xyz, float ox, float oy, float oz, double max_range, bool lazy_eval) noexcept;

  // Traces the 3D DDA ray from origin to end (excluding end), returning flat `[x, y, z, ...]`.
  ::rust::Vec<float> compute_ray(float ox, float oy, float oz, float ex, float ey, float ez) const noexcept;

  // Collects unknown voxel centers inside `[min_xyz, max_xyz]` at `depth` (`0` = max depth 16).
  ::rust::Vec<float> get_unknown_leaf_centers(::std::array<float, 3> min_xyz, ::std::array<float, 3> max_xyz, ::std::uint8_t depth) const noexcept;

  // Estimates outward unit surface normal(s) at `(x, y, z)` as flat `[nx, ny, nz, ...]`.
  ::rust::Vec<float> get_normals(float x, float y, float z, bool unknown_status) const noexcept;

  // Collects all leaves (or leaves overlapping `[min_xyz, max_xyz]`) for C++ `begin_leafs*` iteration.
  ::rust::Vec<::octomap_rs::LeafInfo> collect_leaves() const noexcept;

  ::rust::Vec<::octomap_rs::LeafInfo> collect_leaves_bbx(::std::array<float, 3> min_xyz, ::std::array<float, 3> max_xyz) const noexcept;
  bool search_key(::std::array<::std::uint16_t, 3> key, ::std::uint8_t depth, float &out_log_odds) const noexcept;
  float update_node_key(::std::array<::std::uint16_t, 3> key, bool occupied, bool lazy_eval) noexcept;
  float update_node_log_odds_key(::std::array<::std::uint16_t, 3> key, float log_odds_update, bool lazy_eval) noexcept;
  float set_node_value_key(::std::array<::std::uint16_t, 3> key, float log_odds_value, bool lazy_eval) noexcept;
  bool delete_node_key(::std::array<::std::uint16_t, 3> key, ::std::uint8_t depth) noexcept;

  // Appends the keys traversed from origin to end (excluding end) as flat `[kx, ky, kz, ...]`.
  bool compute_ray_keys(::std::array<float, 3> origin, ::std::array<float, 3> end, ::rust::Vec<::std::uint16_t> &out) const noexcept;

  // Leaves of the tree cut off at `max_depth` (`0` = all), unordered.
  ::rust::Vec<::octomap_rs::LeafKey> collect_leaf_keys(::std::uint8_t max_depth) const noexcept;

  // Same, restricted to nodes overlapping the inclusive key box.
  ::rust::Vec<::octomap_rs::LeafKey> collect_leaf_keys_bbx(::std::array<::std::uint16_t, 3> min_key, ::std::array<::std::uint16_t, 3> max_key, ::std::uint8_t max_depth) const noexcept;

  // Metric bounds in double precision (all zero for an empty tree).
  bool metric_bounds(::std::array<double, 3> &out_min, ::std::array<double, 3> &out_max) const noexcept;

  float occupancy_thres_log() const noexcept;
  float prob_hit_log() const noexcept;
  float prob_miss_log() const noexcept;
  float clamping_thres_min_log() const noexcept;
  float clamping_thres_max_log() const noexcept;

  // Copies sensor model and occupancy threshold (exact log-odds) from another tree.
  void copy_sensor_model(::octomap_rs::OcTreeRs const &other) noexcept;

  void set_resolution(double resolution);
  ::rust::Vec<::std::uint8_t> to_bt_bytes_const() const noexcept;
  ::rust::Vec<::std::uint8_t> to_ot_bytes() const noexcept;

  // Inserts one scan with the rules of the ROS `octomap_server`: rays to `ground` points only
  // clear space, and clipped rays also clear their last voxel. Flat `[x, y, z, ...]`.
  void insert_scan(::rust::Slice<float const> ground, ::rust::Slice<float const> points, ::std::array<float, 3> origin, double max_range) noexcept;

  // Voxels and 2D map that the ROS `octomap_server` publishes, in one parallel pass.
  ::octomap_rs::MapLayers map_layers(::octomap_rs::LayerRequest const &request) const noexcept;

  // Overwrites all leaves in an inclusive key box and refreshes the inner nodes.
  void set_leaf_values_bbx(::std::array<::std::uint16_t, 3> min_key, ::std::array<::std::uint16_t, 3> max_key, float log_odds) noexcept;

  ~OcTreeRs() = delete;

private:
  friend ::rust::layout;
  struct layout {
    static ::std::size_t size() noexcept;
    static ::std::size_t align() noexcept;
  };
};
#endif // CXXBRIDGE1_STRUCT_octomap_rs$OcTreeRs

#ifndef CXXBRIDGE1_STRUCT_octomap_rs$ColorOcTreeRs
#define CXXBRIDGE1_STRUCT_octomap_rs$ColorOcTreeRs
struct ColorOcTreeRs final : public ::rust::Opaque {
  // Inserts a colored point cloud (`xyz` flat `[x,y,z,...]`, `rgb` flat `[r,g,b,...]`).
  void insert_colored_point_cloud(::rust::Slice<float const> xyz, ::rust::Slice<::std::uint8_t const> rgb, float ox, float oy, float oz, double max_range, bool lazy_eval, bool discretize) noexcept;

  // Updates occupancy at `(x, y, z)` in a `ColorOcTreeRs`.
  bool update_color_node(float x, float y, float z, bool occupied, bool lazy_eval) noexcept;

  // Sets the RGB color of the voxel at `(x, y, z)`.
  bool set_node_color(float x, float y, float z, ::std::uint8_t r, ::std::uint8_t g, ::std::uint8_t b) noexcept;

  // Averages an RGB measurement into the voxel at `(x, y, z)`.
  bool average_node_color(float x, float y, float z, ::std::uint8_t r, ::std::uint8_t g, ::std::uint8_t b) noexcept;

  // Integrates a probability-weighted RGB measurement into the voxel at `(x, y, z)`.
  bool integrate_node_color(float x, float y, float z, ::std::uint8_t r, ::std::uint8_t g, ::std::uint8_t b) noexcept;

  // Searches for the voxel at `(x, y, z)`, writing log-odds and RGB into output pointers.
  bool search_color(float x, float y, float z, float &out_log_odds, ::std::array<::std::uint8_t, 3> &out_rgb) const noexcept;

  // Updates inner node occupancy and average child colors bottom-up.
  void update_color_inner_occupancy() noexcept;

  // Prunes identical-occupancy sibling octets (averaging child colors).
  void prune_color() noexcept;

  // Writes full-probability RGB `.ot` file (`id ColorOcTree`).
  void write_color_ot_file(::rust::Str path) const;

  // Writes binary occupancy `.bt` file.
  void write_color_bt_file(::rust::Str path);

  // Returns total node count.
  ::std::size_t color_size() const noexcept;

  // Returns number of nodes with explicit RGB colors stored.
  ::std::size_t num_colored_nodes() const noexcept;

  // Occupancy tree behind the color tree. The mutable one is for settings only.
  ::octomap_rs::OcTreeRs const &color_tree() const noexcept;

  ::octomap_rs::OcTreeRs &color_tree_mut() noexcept;
  bool search_color_key(::std::array<::std::uint16_t, 3> key, ::std::uint8_t depth, float &out_log_odds, ::std::array<::std::uint8_t, 3> &out_rgb) const noexcept;
  float update_color_node_key(::std::array<::std::uint16_t, 3> key, bool occupied, bool lazy_eval) noexcept;
  float update_color_node_log_odds_key(::std::array<::std::uint16_t, 3> key, float log_odds_update, bool lazy_eval) noexcept;
  float set_color_node_value_key(::std::array<::std::uint16_t, 3> key, float log_odds_value, bool lazy_eval) noexcept;

  // `mode`: 0 = set, 1 = average, 2 = integrate. Returns `false` for unknown voxels.
  bool change_node_color_key(::std::array<::std::uint16_t, 3> key, ::std::array<::std::uint8_t, 3> rgb, ::std::uint8_t mode) noexcept;

  // Inserts points without colors.
  void insert_uncolored_point_cloud(::rust::Slice<float const> xyz, ::std::array<float, 3> origin, double max_range, bool lazy_eval, bool discretize) noexcept;

  ::rust::Vec<::octomap_rs::LeafKey> collect_color_leaf_keys(::std::uint8_t max_depth) const noexcept;
  void clear_color() noexcept;
  void expand_color() noexcept;
  ~ColorOcTreeRs() = delete;

private:
  friend ::rust::layout;
  struct layout {
    static ::std::size_t size() noexcept;
    static ::std::size_t align() noexcept;
  };
};
#endif // CXXBRIDGE1_STRUCT_octomap_rs$ColorOcTreeRs

#ifndef CXXBRIDGE1_STRUCT_octomap_rs$EsdfGridRs
#define CXXBRIDGE1_STRUCT_octomap_rs$EsdfGridRs
struct EsdfGridRs final : public ::rust::Opaque {
  // Queries nearest-voxel ESDF distance at `(x, y, z)`.
  bool esdf_distance(float x, float y, float z, float &out_dist) const noexcept;

  // Queries smooth trilinear ESDF distance and gradient at `(x, y, z)`.
  bool esdf_distance_and_gradient(float x, float y, float z, float &out_dist, ::std::array<float, 3> &out_grad) const noexcept;

  // Returns grid dimensions `[nx, ny, nz]`.
  ::std::array<::std::size_t, 3> esdf_dims() const noexcept;

  ~EsdfGridRs() = delete;

private:
  friend ::rust::layout;
  struct layout {
    static ::std::size_t size() noexcept;
    static ::std::size_t align() noexcept;
  };
};
#endif // CXXBRIDGE1_STRUCT_octomap_rs$EsdfGridRs

#ifndef CXXBRIDGE1_STRUCT_octomap_rs$OcTreeStampedRs
#define CXXBRIDGE1_STRUCT_octomap_rs$OcTreeStampedRs
struct OcTreeStampedRs final : public ::rust::Opaque {
  // Inserts a point cloud in parallel and stamps obstacle endpoints with `timestamp`.
  void insert_point_cloud_stamped(::rust::Slice<float const> xyz, float ox, float oy, float oz, ::std::uint32_t timestamp, double max_range, bool lazy_eval, bool discretize) noexcept;

  // Degrades occupied voxels older than `current_time - time_thres` (deterministic).
  ::std::size_t degrade_outdated_nodes_at(::std::uint32_t current_time, ::std::uint32_t time_thres) noexcept;

  // Degrades occupied voxels older than `time_thres` seconds relative to wall-clock time.
  ::std::size_t degrade_outdated_nodes(::std::uint32_t time_thres) noexcept;

  // Searches for `(x, y, z)` in a stamped tree, writing log-odds and timestamp.
  bool search_stamped(float x, float y, float z, float &out_log_odds, ::std::uint32_t &out_timestamp) const noexcept;

  // Writes `.ot` file (`id OcTreeStamped`).
  void write_stamped_ot_file(::rust::Str path) const;

  // Returns total node count.
  ::std::size_t stamped_size() const noexcept;

  // Returns latest update timestamp.
  ::std::uint32_t last_update_time() const noexcept;

  // Occupancy tree behind the stamped tree. The mutable one is for settings only.
  ::octomap_rs::OcTreeRs const &stamped_tree() const noexcept;

  ::octomap_rs::OcTreeRs &stamped_tree_mut() noexcept;
  bool search_stamped_key(::std::array<::std::uint16_t, 3> key, ::std::uint8_t depth, float &out_log_odds, ::std::uint32_t &out_timestamp) const noexcept;
  float update_node_stamped_key(::std::array<::std::uint16_t, 3> key, bool occupied, ::std::uint32_t timestamp, bool lazy_eval) noexcept;
  ::rust::Vec<::octomap_rs::LeafKey> collect_stamped_leaf_keys(::std::uint8_t max_depth) const noexcept;
  void clear_stamped() noexcept;
  void prune_stamped() noexcept;
  void update_stamped_inner_occupancy() noexcept;
  ~OcTreeStampedRs() = delete;

private:
  friend ::rust::layout;
  struct layout {
    static ::std::size_t size() noexcept;
    static ::std::size_t align() noexcept;
  };
};
#endif // CXXBRIDGE1_STRUCT_octomap_rs$OcTreeStampedRs

// Configures the global Rayon worker thread count (must be called before first parallel call).
// Returns `true` if successfully set, `false` if the global pool was already initialized.
bool set_num_threads(::std::size_t num_threads) noexcept;

// Returns the active number of Rayon worker threads.
::std::size_t current_num_threads() noexcept;

// Creates a new empty `OcTreeRs` with the specified voxel `resolution` (meters).
// Returns an error (C++ exception) if `resolution <= 0` or non-finite.
::rust::Box<::octomap_rs::OcTreeRs> new_octree(double resolution);

// Loads an `OcTreeRs` from an upstream-compatible `.bt` binary file.
::rust::Box<::octomap_rs::OcTreeRs> read_bt_file(::rust::Str path);

// Loads a full-probability `OcTreeRs` from an upstream-compatible `.ot` file.
::rust::Box<::octomap_rs::OcTreeRs> read_ot_file(::rust::Str path);

// Decodes a full-probability `octomap_msgs/msg/Octomap.data` payload (`binary = false`).
::rust::Box<::octomap_rs::OcTreeRs> octree_from_ros_msg_full(double resolution, ::rust::Slice<::std::uint8_t const> data);

::rust::Box<::octomap_rs::OcTreeRs> clone_octree(::octomap_rs::OcTreeRs const &tree) noexcept;

// In-memory `.bt` / `.ot` files (with header).
::rust::Box<::octomap_rs::OcTreeRs> octree_from_bt_bytes(::rust::Slice<::std::uint8_t const> data);

::rust::Box<::octomap_rs::OcTreeRs> octree_from_ot_bytes(::rust::Slice<::std::uint8_t const> data);

// Decodes a binary `octomap_msgs/msg/Octomap.data` payload (`binary = true`).
::rust::Box<::octomap_rs::OcTreeRs> octree_from_ros_msg_binary(double resolution, ::rust::Slice<::std::uint8_t const> data);

// Creates a new empty `OcTreeStampedRs` with temporal decay support.
::rust::Box<::octomap_rs::OcTreeStampedRs> new_stamped_octree(double resolution);

// Loads an `OcTreeStampedRs` from an `.ot` file (`id OcTreeStamped`).
::rust::Box<::octomap_rs::OcTreeStampedRs> read_stamped_ot_file(::rust::Str path);

::rust::Box<::octomap_rs::OcTreeStampedRs> clone_stamped(::octomap_rs::OcTreeStampedRs const &tree) noexcept;

// Creates a new empty RGB `ColorOcTreeRs` with the specified `resolution` (meters).
::rust::Box<::octomap_rs::ColorOcTreeRs> new_color_octree(double resolution);

// Loads a `ColorOcTreeRs` from an upstream-compatible `.ot` file (`id ColorOcTree`).
::rust::Box<::octomap_rs::ColorOcTreeRs> read_color_ot_file(::rust::Str path);

::rust::Box<::octomap_rs::ColorOcTreeRs> clone_color(::octomap_rs::ColorOcTreeRs const &tree) noexcept;
} // namespace octomap_rs

#ifdef __clang__
#pragma clang diagnostic pop
#endif // __clang__

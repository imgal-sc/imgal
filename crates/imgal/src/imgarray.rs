//! Array module, contains the ImgArray struct and helper functions.

use std::fmt::Debug;
use std::ops::{Index, IndexMut};
use std::sync::atomic::*;

pub trait Data: Debug + Send + Sized + Sync {
    /// A zero or false data value.
    fn zero() -> Self;
}

impl Data for bool {
    #[inline]
    fn zero() -> Self {
        false
    }
}

impl Data for usize {
    #[inline]
    fn zero() -> Self {
        0_usize
    }
}

impl Data for u8 {
    #[inline]
    fn zero() -> Self {
        0_u8
    }
}

impl Data for u16 {
    #[inline]
    fn zero() -> Self {
        0_u16
    }
}

impl Data for u32 {
    #[inline]
    fn zero() -> Self {
        0_u32
    }
}

impl Data for u64 {
    #[inline]
    fn zero() -> Self {
        0_u64
    }
}

impl Data for isize {
    #[inline]
    fn zero() -> Self {
        0_isize
    }
}

impl Data for i8 {
    #[inline]
    fn zero() -> Self {
        0_i8
    }
}

impl Data for i16 {
    #[inline]
    fn zero() -> Self {
        0_i16
    }
}

impl Data for i32 {
    #[inline]
    fn zero() -> Self {
        0_i32
    }
}

impl Data for i64 {
    #[inline]
    fn zero() -> Self {
        0_i64
    }
}

impl Data for f32 {
    #[inline]
    fn zero() -> Self {
        0.0_f32
    }
}

impl Data for f64 {
    #[inline]
    fn zero() -> Self {
        0.0_f64
    }
}

impl Data for AtomicBool {
    #[inline]
    fn zero() -> Self {
        AtomicBool::new(false)
    }
}

impl Data for AtomicUsize {
    #[inline]
    fn zero() -> Self {
        AtomicUsize::new(0)
    }
}

impl Data for AtomicU8 {
    #[inline]
    fn zero() -> Self {
        AtomicU8::new(0)
    }
}

impl Data for AtomicU16 {
    #[inline]
    fn zero() -> Self {
        AtomicU16::new(0)
    }
}

impl Data for AtomicU32 {
    #[inline]
    fn zero() -> Self {
        AtomicU32::new(0)
    }
}

impl Data for AtomicU64 {
    #[inline]
    fn zero() -> Self {
        AtomicU64::new(0)
    }
}

impl Data for AtomicIsize {
    #[inline]
    fn zero() -> Self {
        AtomicIsize::new(0)
    }
}

impl Data for AtomicI8 {
    #[inline]
    fn zero() -> Self {
        AtomicI8::new(0)
    }
}

impl Data for AtomicI16 {
    #[inline]
    fn zero() -> Self {
        AtomicI16::new(0)
    }
}

impl Data for AtomicI32 {
    #[inline]
    fn zero() -> Self {
        AtomicI32::new(0)
    }
}

impl Data for AtomicI64 {
    #[inline]
    fn zero() -> Self {
        AtomicI64::new(0)
    }
}

/// TODO
#[derive(Clone, Copy, Debug)]
pub enum MemoryOrder {
    C,
    F,
}

/// TODO
#[derive(Debug)]
pub struct ImgArray<T>
where
    T: Data,
{
    pub order: MemoryOrder,
    data: Vec<T>,
    shape: Vec<usize>,
    size: usize,
    strides: Vec<usize>,
}

impl<T> ImgArray<T>
where
    T: Data,
{
    /// Creare a new ImgArray from raw data and shape.
    pub fn new(data: Vec<T>, shape: Vec<usize>, order: Option<MemoryOrder>) -> Self {
        let order = order.unwrap_or(MemoryOrder::C);
        let size = data.len();
        Self {
            order,
            data,
            strides: array_strides(&shape, order),
            shape,
            size,
        }
    }

    /// Create an ImgArray with default values.
    pub fn zeros(shape: Vec<usize>, order: Option<MemoryOrder>) -> Self {
        let order = order.unwrap_or(MemoryOrder::C);
        let size = shape.iter().product::<usize>();
        let data = (0..size).map(|_| T::zero()).collect::<Vec<T>>();
        Self {
            order,
            data,
            strides: array_strides(&shape, order),
            shape,
            size,
        }
    }
}

impl<T> ImgArray<T>
where
    T: Data,
{
    /// TODO
    pub fn iter(&self) -> std::slice::Iter<'_, T> {
        self.data.iter()
    }

    /// TODO
    pub fn iter_mut(&mut self) -> std::slice::IterMut<'_, T> {
        self.data.iter_mut()
    }

    /// TODO
    pub fn shape(&self) -> &[usize] {
        &self.shape
    }

    /// TODO
    pub fn size(&self) -> usize {
        self.size
    }

    /// TODO
    pub fn strides(&self) -> &[usize] {
        &self.strides
    }

    /// Compute the index offset of an `ImgArray`.
    ///
    /// # Arguments
    ///
    /// * `idx`: The `ImgArray` index slice.
    ///
    /// # Returns
    ///
    /// * `usize`: The index into the flat raw data.
    fn index_offset(&self, idx: &[usize]) -> usize {
        idx.iter()
            .zip(self.strides.iter())
            .map(|(i, s)| i * s)
            .sum()
    }
}

impl<T, const D: usize> Index<[usize; D]> for ImgArray<T>
where
    T: Data,
{
    type Output = T;
    fn index(&self, idx: [usize; D]) -> &T {
        &self.data[self.index_offset(&idx)]
    }
}

impl<T, const D: usize> IndexMut<[usize; D]> for ImgArray<T>
where
    T: Data,
{
    fn index_mut(&mut self, idx: [usize; D]) -> &mut T {
        let i = self.index_offset(&idx);
        &mut self.data[i]
    }
}

impl<T> IntoIterator for ImgArray<T>
where
    T: Data,
{
    type Item = T;
    type IntoIter = std::vec::IntoIter<T>;
    fn into_iter(self) -> Self::IntoIter {
        self.data.into_iter()
    }
}

impl<'a, T> IntoIterator for &'a ImgArray<T>
where
    T: Data,
{
    type Item = &'a T;
    type IntoIter = std::slice::Iter<'a, T>;
    fn into_iter(self) -> Self::IntoIter {
        self.data.iter()
    }
}

impl<'a, T> IntoIterator for &'a mut ImgArray<T>
where
    T: Data,
{
    type Item = &'a mut T;
    type IntoIter = std::slice::IterMut<'a, T>;
    fn into_iter(self) -> Self::IntoIter {
        self.data.iter_mut()
    }
}

/// Compute the array strides of an `ImgArray`.
///
/// # Arguments
///
/// * `shape`: The shape of the `ImgArray`.
/// * `order`: The memory order (`C` or `F`) of the `ImgArray`.
///
/// # Returns
///
/// * `Vec<usize>`: The strides.
fn array_strides(shape: &[usize], order: MemoryOrder) -> Vec<usize> {
    let n = shape.len();
    let mut strides = vec![1_usize; n];
    match order {
        MemoryOrder::C => (0..n.saturating_sub(1)).rev().for_each(|d| {
            strides[d] = strides[d + 1] * shape[d + 1];
        }),
        MemoryOrder::F => (1..n).for_each(|d| {
            strides[d] = strides[d - 1] * shape[d - 1];
        }),
    }
    strides
}

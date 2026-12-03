use std::ops::{Index, IndexMut};

use crate::array::Data;

/// Array memory order.
///
/// Memory order defines an `ImgArray<T>`'s indexing and strides.
#[derive(Clone, Copy, Debug)]
pub enum MemoryOrder {
    C,
    F,
}

/// An *n*-dimensional array representing image data.
///
/// The `ImgArray<T>` is a general array container representing *n*-dimensional
/// image data.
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
    /// Creare a new `ImgArray<T>` from raw data and shape.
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

    /// Create an `ImgArray<T>` with default values.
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
    /// Return an iterator of references to the elements of the `ImgArray<T>`.
    pub fn iter(&self) -> std::slice::Iter<'_, T> {
        self.data.iter()
    }

    /// Return an iterator of mutable references to the elements of the
    /// `ImgArray<T>`.
    pub fn iter_mut(&mut self) -> std::slice::IterMut<'_, T> {
        self.data.iter_mut()
    }

    /// Return the shape of the `ImgArray<T>` as a slice.
    pub fn shape(&self) -> &[usize] {
        &self.shape
    }

    /// Return the size of the `ImgArray<T>`.
    pub fn size(&self) -> usize {
        self.size
    }

    /// Return the strides of the `ImgArray<T>` as a slice.
    pub fn strides(&self) -> &[usize] {
        &self.strides
    }

    /// Compute the index offset of an `ImgArray<T>`.
    ///
    /// # Arguments
    ///
    /// * `idx`: The `ImgArray<T>` index slice.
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

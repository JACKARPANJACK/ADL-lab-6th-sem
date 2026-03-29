import numpy as np

empty_array = np.empty((3,3))
filled_array = np.full((3,3), 7)

zero_array = np.zeros((2,4))
one_array = np.ones((4,4))


def contains_row(arr, row):
    return any(np.array_equal(row, r) for r in arr)

def remove_non_numeric_rows(arr):
    return np.array([row for row in arr if np.issubdtype(row.dtype, np.number)])

def remove_singleton_dimensions(arr):
    return np.squeeze(arr)

def count_sequence(arr, seq):
    count = 0
    for i in range(len(arr) - len(seq) + 1):
        if np.array_equal(arr[i:i+len(seq)], seq):
            count += 1
    return count

def most_frequent(arr):
    vals, counts = np.unique(arr, return_counts=True) #put unique elements of array and their counts into two arrays
    return vals[np.argmax(counts)]                  #Return the most frequent element in the array

def combine_arrays(one_d, two_d):
    return np.vstack((two_d, one_d)) #Stack 1D array as a new row at the bottom of the 2D array 

def all_combinations(a, b):
    return np.array(np.meshgrid(a, b)).T.reshape(-1, 2) #all combinations of array a and b 

def arrays_equal(a, b):
    return np.array_equal(a , b) 

def contains_values(arr, values):
    return np.isin(values, arr)

def get_diagonals_3d(arr):
    return np.array([np.diag(m) for m in arr])

def flatten_matrix(arr):
    return arr.flatten()

def flatten_matrix_2d(arr):
    return arr.ravel()

def Move_axis(arr,src,dst):
    return np.moveaxis(arr,src,dst)

def swap_axis(arr,axis1,axis2):
    return np.moveaxis(arr,axis1,axis2)

def fibonacci_binet(n):
    phi = (1 + np.sqrt(5)) / 2
    return int((phi**n - (-phi)**(-n)) / np.sqrt(5))

def count_nonzero(arr):
    return np.count_nonzero(arr)

def count_axis(arr, axis):
    return arr.shape[axis]

def trim_zeros(arr):
    return np.trim_zeros(arr)

def change_type(arr, dtype):
    return arr.astype(dtype)

def reverse_array(arr):
    return arr[::-1]


def make_read_only(arr):
    arr.flags.writeable = False
    return arr

if __name__ == "__main__":
    print("All NumPy functions loaded successfully!")
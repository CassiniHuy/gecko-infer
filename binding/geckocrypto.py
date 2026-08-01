#!/usr/bin/env python3
import ctypes
import numpy as np
import os


# Load the shared library
lib = ctypes.CDLL(os.path.join(os.path.dirname(__file__), "libgeckocrypto.so"))

#######################################################################################
# Type Declarations for C functions
#######################################################################################

# --- Free Bytes Buffer ---
lib.CFreeBytesPtr.argtypes = (ctypes.POINTER(ctypes.c_ubyte),)
lib.CFreeBytesPtr.restype = None
lib.CFreeBytesPtrPtr.argtypes = (ctypes.POINTER(ctypes.POINTER(ctypes.c_ubyte)), ctypes.c_int)
lib.CFreeBytesPtrPtr.restype = None
lib.CFreeDoublePtr.argtypes = (ctypes.POINTER(ctypes.c_double),)
lib.CFreeDoublePtr.restype = None

# --- Crypto Parameter Selection ---
lib.GenParamsBinary_C.argtypes = (ctypes.c_int, ctypes.POINTER(ctypes.c_int))
lib.GenParamsBinary_C.restype  = ctypes.POINTER(ctypes.c_ubyte)

lib.PrintParamsBinary_C.argtypes = (
    ctypes.POINTER(ctypes.c_ubyte),  # paramPtr
    ctypes.c_int                     # paramLen
)
lib.PrintParamsBinary_C.restype = None

# --- Client-side functions ---
lib.GenClientKeyBinarys_C.argtypes = (
    ctypes.POINTER(ctypes.c_ubyte),  # paramsHandle
    ctypes.c_int,  # paramLen
    ctypes.POINTER(ctypes.POINTER(ctypes.c_ubyte)),  # outSkPtr
    ctypes.POINTER(ctypes.c_int),  # outSkLen
    ctypes.POINTER(ctypes.POINTER(ctypes.c_ubyte)),  # outPubPtr
    ctypes.POINTER(ctypes.c_int),  # outPubLen
    ctypes.POINTER(ctypes.POINTER(ctypes.c_ubyte)),  # outRelinPtr
    ctypes.POINTER(ctypes.c_int),  # outRelinLen
    ctypes.POINTER(ctypes.POINTER(ctypes.POINTER(ctypes.c_ubyte))),  # outGkPtrs
    ctypes.POINTER(ctypes.POINTER(ctypes.c_int)),  # outGkLen
    ctypes.POINTER(ctypes.c_int)   # outGkCount
)
lib.GenClientKeyBinarys_C.restype = None

lib.GenEncryptedBinarys_C.argtypes = (
    ctypes.POINTER(ctypes.c_ubyte),  # paramPtr
    ctypes.c_int,  # paramLen
    ctypes.POINTER(ctypes.c_ubyte),  # pubPtr
    ctypes.c_int,  # pubLen
    ctypes.POINTER(ctypes.c_double),  # valsPtr
    ctypes.c_int,      # valsLen
    ctypes.POINTER(ctypes.POINTER(ctypes.POINTER(ctypes.c_ubyte))),  # outArr
    ctypes.POINTER(ctypes.c_int),  # outLens
    ctypes.POINTER(ctypes.c_int)       # outCount
)
lib.GenEncryptedBinarys_C.restype = None


lib.DecryptValues_C.argtypes = (
    ctypes.POINTER(ctypes.c_ubyte),  # paramPtr
    ctypes.c_int,                  # paramLen
    ctypes.POINTER(ctypes.c_ubyte),  # skPtr
    ctypes.c_int,                  # skLen
    ctypes.POINTER(ctypes.POINTER(ctypes.c_ubyte)),  # ctArr
    ctypes.c_int,                  # ctLen
    ctypes.c_int,                     # ctCount
    ctypes.POINTER(ctypes.POINTER(ctypes.c_double)),  # outVals
    ctypes.POINTER(ctypes.c_int)      # outCount
)
lib.DecryptValues_C.restype = None

# --- Server-side setup / infer ---
lib.GenModelParamBytes_C.argtypes = (
    ctypes.POINTER(ctypes.c_ubyte),  # paramPtr
    ctypes.c_int,                  # paramLen
    ctypes.POINTER(ctypes.c_char),    # modelPath
    ctypes.c_int,                  # nClass
    ctypes.POINTER(ctypes.c_int)   # outLen
)
lib.GenModelParamBytes_C.restype = ctypes.POINTER(ctypes.c_ubyte)

lib.GetLatentOutputs_C.argtypes = (
    ctypes.POINTER(ctypes.c_ubyte),  # paramPtr
    ctypes.c_int,                  # paramLen
    ctypes.POINTER(ctypes.c_ubyte),  # pubPtr
    ctypes.c_int,                  # pubLen
    ctypes.POINTER(ctypes.c_ubyte),  # relPtr
    ctypes.c_int,                  # relLen
    ctypes.POINTER(ctypes.POINTER(ctypes.c_ubyte)),  # gkPtrs
    ctypes.POINTER(ctypes.c_int),     # gkLens
    ctypes.c_int,                     # gkCount
    ctypes.POINTER(ctypes.c_ubyte),  # modelPtr
    ctypes.c_int,                  # modelLen
    ctypes.POINTER(ctypes.POINTER(ctypes.c_ubyte)),  # inArr
    ctypes.c_int,  # inLens
    ctypes.c_int,                     # inCount
    ctypes.POINTER(ctypes.c_int),   # outLen
    ctypes.POINTER(ctypes.c_double)  # outRuntime
)
lib.GetLatentOutputs_C.restype = ctypes.POINTER(ctypes.c_ubyte)


#######################################################################################
# Helper Functions for Memory Management and Data Conversion
#######################################################################################

C_POINTER_UCHAR = ctypes.POINTER(ctypes.c_ubyte)
C_POINTER_POINTER_UCHAR = ctypes.POINTER(C_POINTER_UCHAR)
C_POINTER_INT = ctypes.POINTER(ctypes.c_int)
C_POINTER_DOUBLE = ctypes.POINTER(ctypes.c_double)

# --- Free C-allocated buffers ---
def free_bytes_ptr(ptr: C_POINTER_UCHAR) -> None:
    ''' Free a single C-allocated bytes pointer.
    Args:
        ptr (C_POINTER_UCHAR): Pointer to the C-allocated bytes.
    '''
    if ptr:
        lib.CFreeBytesPtr(ptr)

def free_bytes_ptr_ptr(ptrs: C_POINTER_POINTER_UCHAR, count: int):
    """ Free a list of C-allocated bytes pointers.
    Args:
        ptrs (C_POINTER_POINTER_UCHAR): Pointer to an array of C-allocated bytes pointers.
        count (int): Number of pointers in the array.
    """
    if ptrs:
        lib.CFreeBytesPtrPtr(ptrs, count)

# --- Helps for data conversion ---
def get_bytes_nd_free_ptr(ptr: C_POINTER_UCHAR, length: int) -> bytes:
    """ Extract bytes from a C-allocated pointer and free it.
    Args:
        ptr (C_POINTER_UCHAR): Pointer to the C-allocated bytes.
        length (int): Length of the bytes to extract.
    Returns:
        bytes: The extracted bytes.
    """
    buf = bytes(ctypes.string_at(ptr, length))
    lib.CFreeBytesPtr(ptr)
    return buf

def get_bytes_list_nd_free_ptrs(ptrs: C_POINTER_POINTER_UCHAR, 
                                lens: int | C_POINTER_INT, 
                                count: int) -> list[bytes]:
    """ Extract a list of bytes from C-allocated pointers and free them.
    Args:
        ptrs (C_POINTER_POINTER_UCHAR): Pointer to an array of C-allocated bytes pointers.
        lens (int | C_POINTER_INT): Length of each bytes pointer or a pointer to lengths array.
        count (int): Number of pointers in the array.
    Returns:
        list[bytes]: List of extracted bytes.
    """
    # Get lengths for each pointer
    if isinstance(lens, int):
        lens = [lens] * count
    else:
        lens_array = ctypes.cast(lens, ctypes.POINTER(ctypes.c_int * count)).contents
        lens = [lens_array[i] for i in range(count)]
    # Extract bytes from each pointer
    ptrs_array = ctypes.cast(ptrs, ctypes.POINTER(ctypes.POINTER(ctypes.c_ubyte) * count)).contents
    bytes_list = [bytes(ctypes.string_at(ptrs_array[i], lens[i])) for i in range(count)]
    # Free each pointer
    free_bytes_ptr_ptr(ptrs, count)
    return bytes_list

def get_data_nd_free_ptr(ptr: C_POINTER_DOUBLE, length: int) -> np.ndarray:
    """ Extract a numpy array from a C-allocated pointer and free it.
    Args:
        ptr (C_POINTER_DOUBLE): Pointer to the C-allocated doubles.
        length (int): Length of the array to extract.
    Returns:
        np.ndarray: The extracted numpy array.
    """
    data = np.ctypeslib.as_array(ptr, shape=(length,)).copy()
    lib.CFreeDoublePtr(ptr)
    return data

def to_c_ptr_uchar(data: bytes) -> tuple[C_POINTER_UCHAR, ctypes.c_int]:
    """ Convert bytes to a C pointer and length.
    Args:
        data (bytes): The bytes to convert.
    Returns:
        tuple[C_POINTER_UCHAR, ctypes.c_int]: A tuple containing the C pointer to the bytes and its length.
    """
    ptr, length = ctypes.create_string_buffer(data), ctypes.c_int(len(data))
    ptr = ctypes.cast(ptr, ctypes.POINTER(ctypes.c_ubyte))
    return ptr, length

def to_c_ptr_ptr_uchar(data_list: list[bytes]
                    ) -> tuple[C_POINTER_POINTER_UCHAR, C_POINTER_INT, ctypes.c_int]:
    """ Convert a list of bytes to a C pointer array and lengths.
    Args:
        data_list (list[bytes]): List of bytes to convert.
    Returns:
        tuple[C_POINTER_POINTER_UCHAR, C_POINTER_INT, ctypes.c_int]:
            A tuple containing a pointer to an array of C pointers to the bytes, a pointer to an array of lengths, and the count of items.
    """
    array_ptrs = (ctypes.POINTER(ctypes.c_ubyte) * len(data_list))(*[
        ctypes.cast(ctypes.create_string_buffer(data), ctypes.POINTER(ctypes.c_ubyte)) for data in data_list
    ])
    lens_ptrs = (ctypes.c_int * len(data_list))(*[len(data) for data in data_list])
    return array_ptrs, lens_ptrs, ctypes.c_int(len(data_list))

def to_c_ptr_double(data: np.ndarray) -> tuple[C_POINTER_DOUBLE, ctypes.c_int]:
    """ Convert a numpy array of doubles to a C pointer and length.
    Args:
        data (np.ndarray): The numpy array to convert.
    Returns:
        tuple[C_POINTER_DOUBLE, ctypes.c_int]: A tuple containing the C pointer to the doubles and its length.
    """
    if data.dtype != np.float64:
        data = data.astype(np.float64)
    return data.ctypes.data_as(ctypes.POINTER(ctypes.c_double)), ctypes.c_int(data.size)



#######################################################################################
# Main Crypto Functions
#######################################################################################

# --- Crypto Parameter Selection ---
def gen_params(depth: int) -> bytes:
    # call C to generate params binary
    depth = ctypes.c_int(depth)
    size = ctypes.c_int()
    ptr = lib.GenParamsBinary_C(depth, ctypes.byref(size))
    buf = get_bytes_nd_free_ptr(ptr, size.value)
    return buf

def print_params(params: bytes) -> None:
    """ Print the parameters in a human-readable format.
    Args:
        params (bytes): The parameters to print.
    """
    param_ptr, param_len = to_c_ptr_uchar(params)
    lib.PrintParamsBinary_C(param_ptr, param_len)

# --- Client-side Crypto ---
def gen_client_keys(params: bytes) -> tuple[bytes, bytes, bytes, list[bytes]]:
    param_ptr, param_len = to_c_ptr_uchar(params)
    # prepare outputs
    sk_ptr = ctypes.POINTER(ctypes.c_ubyte)()
    sk_len = ctypes.c_int()
    pub_ptr = ctypes.POINTER(ctypes.c_ubyte)()
    pub_len = ctypes.c_int()
    rel_ptr = ctypes.POINTER(ctypes.c_ubyte)()
    rel_len = ctypes.c_int()
    # gk pointers array
    gk_ptrs = ctypes.POINTER(ctypes.POINTER(ctypes.c_ubyte))()
    gk_lens = ctypes.POINTER(ctypes.c_int)()
    gk_count = ctypes.c_int()

    # call C
    lib.GenClientKeyBinarys_C(
        param_ptr, param_len,
        ctypes.byref(sk_ptr), ctypes.byref(sk_len),
        ctypes.byref(pub_ptr), ctypes.byref(pub_len),
        ctypes.byref(rel_ptr), ctypes.byref(rel_len),
        ctypes.byref(gk_ptrs), ctypes.byref(gk_lens), ctypes.byref(gk_count)
    )
    # extract bytes
    sk = get_bytes_nd_free_ptr(sk_ptr, sk_len.value)
    pub = get_bytes_nd_free_ptr(pub_ptr, pub_len.value)
    rel = get_bytes_nd_free_ptr(rel_ptr, rel_len.value)
    gks = get_bytes_list_nd_free_ptrs(gk_ptrs, gk_lens, gk_count.value)
    return sk, pub, rel, gks

def encrypt_vector(params: bytes, pub: bytes, values: np.ndarray) -> list[bytes]:
    param_ptr, param_len = to_c_ptr_uchar(params)
    pub_ptr, pub_len = to_c_ptr_uchar(pub)
    vals_ptr, vals_len = to_c_ptr_double(values)
    arr_ptr = ctypes.POINTER(ctypes.POINTER(ctypes.c_ubyte))()
    lens = ctypes.c_int()
    count = ctypes.c_int()
    lib.GenEncryptedBinarys_C(
        param_ptr, param_len,
        pub_ptr, pub_len,
        vals_ptr, vals_len,
        ctypes.byref(arr_ptr), ctypes.byref(lens), ctypes.byref(count)
    )
    # parse ciphertext binaries into list of bytes
    cts = get_bytes_list_nd_free_ptrs(arr_ptr, lens.value, count.value)
    return cts

def decrypt_outputs(params: bytes, sk: bytes, cts: list[bytes]) -> np.ndarray:
    params_ptr, params_len = to_c_ptr_uchar(params)
    sk_ptr, sk_len = to_c_ptr_uchar(sk)
    # prepare array of pointers
    at_arr, _, ct_count = to_c_ptr_ptr_uchar(cts)
    ct_len = ctypes.c_int(len(cts[0]))
    out_vals_ptr = ctypes.POINTER(ctypes.c_double)()
    out_count = ctypes.c_int()
    lib.DecryptValues_C(
        params_ptr, params_len,
        sk_ptr, sk_len,
        at_arr, ct_len, ct_count,
        ctypes.byref(out_vals_ptr), ctypes.byref(out_count)
    )
    # extract doubles
    dll = get_data_nd_free_ptr(out_vals_ptr, out_count.value)
    return dll

# --- Server: load model parameters ---
def load_model(params: bytes, model_path: str, n_classes: int) -> bytes:
    params_ptr, param_len = to_c_ptr_uchar(params)
    assert model_path.isascii(), "Model path must be ASCII"
    model_path = ctypes.create_string_buffer(bytes([ord(c) for c in model_path]), len(model_path))
    n_classes = ctypes.c_int(n_classes)
    out_len = ctypes.c_int()
    model_ptr = lib.GenModelParamBytes_C(
        params_ptr, param_len,
        model_path, n_classes,
        ctypes.byref(out_len)
    )
    model_bytes = get_bytes_nd_free_ptr(model_ptr, out_len.value)
    return model_bytes

def run_model(params: bytes, pub: bytes, rel: bytes, gks: list[bytes], model_bytes: bytes, cts: list[bytes]) -> tuple[bytes, float]:
    param_ptr, param_len = to_c_ptr_uchar(params)
    pub_ptr, pub_len = to_c_ptr_uchar(pub)
    rel_ptr, rel_len = to_c_ptr_uchar(rel)
    gk_ptrs, gk_lens, gk_count = to_c_ptr_ptr_uchar(gks)
    model_ptr, model_len = to_c_ptr_uchar(model_bytes)
    in_arr, _, in_count = to_c_ptr_ptr_uchar(cts)
    in_lens = ctypes.c_int(len(cts[0]))
    out_len = ctypes.c_int()
    out_runtime = ctypes.c_double()

    out_ptr = lib.GetLatentOutputs_C(
        param_ptr, param_len,
        pub_ptr, pub_len,
        rel_ptr, rel_len,
        gk_ptrs, gk_lens, gk_count,
        model_ptr, model_len,
        in_arr, in_lens, in_count,
        ctypes.byref(out_len),
        ctypes.byref(out_runtime)
    )
    ct_latent_output = get_bytes_nd_free_ptr(out_ptr, out_len.value)
    return ct_latent_output, out_runtime.value

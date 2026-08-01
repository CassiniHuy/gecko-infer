import numpy as np
import torch
import gecko.module as geckomodule
from logging import Logger
from binding.geckocrypto import (
    gen_params, print_params, gen_client_keys,
    encrypt_vector, decrypt_outputs,
)

class FHEClient:
    """Client interface to encrypt and decrypt FHE data associated to a Filter."""

    def __init__(self, params_depth: int, prior_dir: str, logger: Logger):
        """Initialize the FHE interface.

        Args:
            params_depth (int): The depth of required CKKS parameters.
            prior_dir (Path): The path to the directory where the prior is saved.
        """
        self.prior_dir = prior_dir
        self.logger = logger
        self.params_depth = params_depth

        self.logger.info(f"Setting up parameters with depth {self.params_depth}")
        self.params = gen_params(params_depth)
        print(f"CKKS parameters set with depth {self.params_depth}:")
        print_params(self.params)

        self.logger.info(f"Loading domain prior from: {self.prior_dir}")
        self.x_prior = geckomodule.InputBackbonePrior.load(self.prior_dir)
        self.x_prior.cuda()
        self.logger.info(f"Domain prior loaded with notation: {self.x_prior.notation_str()}")
    
    def generate_keys(self) -> tuple[bytes, bytes, bytes, list[bytes]]:
        sk_key, pub_key, rel_key, gk_keys = gen_client_keys(self.params)
        self.logger.info(f"Generated keys: sk_key={len(sk_key)} bytes, pub_key={len(pub_key)} bytes, rel_key={len(rel_key)} bytes, gk_keys={len(gk_keys)} items")
        return sk_key, pub_key, rel_key, gk_keys
        
    def _prior_infer(self, raw_input: np.ndarray) -> np.ndarray:
        """Infer the latent representation from the raw input using the prior.

        Args:
            raw_input (np.ndarray): The raw input data of shape [C, H, W] to be transformed.
        
        Returns:
            np.ndarray: The latent representation of shape [D,] of the input data.
        """
        input_tensor = torch.tensor(raw_input, dtype=torch.float32).unsqueeze(0).cuda()
        latent_tensor = self.x_prior.inverse(input_tensor)
        return latent_tensor.detach().cpu().numpy().squeeze()
    
    def _encrypt_latent(self, latent_input: np.ndarray, pub_key: bytes) -> list[bytes]:
        """Encrypt the latent input using the public key.

        Args:
            latent_input (np.ndarray): The latent input data of shape [D,] to be encrypted.
        
        Returns:
            list[bytes]: The encrypted latent input in ciphertexts.
        """
        return encrypt_vector(self.params, pub_key, latent_input)

    def encode_nd_encrypt(self, raw_input: np.ndarray, pub_key: bytes) -> list[bytes]:
        self.logger.info(f"Inferring latent representation from raw input of shape {raw_input.shape}")
        latent_input = self._prior_infer(raw_input)
        self.logger.info(f"Latent representation inferred with shape {latent_input.shape}")

        self.logger.info(f"Encrypting latent input of shape {latent_input.shape}")
        latent_input_cts = self._encrypt_latent(latent_input, pub_key)
        self.logger.info(f"Latent input encrypted with {len(latent_input_cts)} ciphertexts")
        return latent_input_cts
    
    def _decrypt_outputs(self, out_ct: bytes, sk_key: bytes) -> np.ndarray:
        """Decrypt the output ciphertext using the secret key.

        Args:
            out_ct (bytes): The output ciphertext to be decrypted.
        
        Returns:
            np.ndarray: The decrypted outputs.
        """
        decrypted_outputs = decrypt_outputs(self.params, sk_key, [out_ct])
        return decrypted_outputs
    
    def decrypt_probs(self, out_ct: bytes, n_class: int, sk_key: bytes) -> np.ndarray:
        """Decrypt the output ciphertext and return the index of the maximum value.

        Args:
            out_ct (bytes): The output ciphertext to be decrypted.
            n_class (int): The number of classes for the output.
        
        Returns:
            np.ndarray: The probabilities of the output classes.
        """
        self.logger.info(f"Decrypting output ciphertext of {len(out_ct)} bytes.")
        decrypted_outputs = self._decrypt_outputs(out_ct, sk_key)
        self.logger.info(f"Decryption completed with {len(decrypted_outputs)} outputs")
        probs = decrypted_outputs[:n_class]
        return probs
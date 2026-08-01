import sys, os
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '../')))

import gradio as gr
import numpy as np

from PIL import Image
from logging import Logger
from requests import HTTPError

import client_static as statics
from client_configs import res_map, app_address, app_port
from client_compute import FHEClient
from client_utils import push_keys, push_inputs, get_latent_output

class DemoUserWebUI:
    def __init__(self, model_name: str, logger: Logger):
        self.model_name = model_name
        self.logger = logger
        self.circuit_depth = res_map[self.model_name]['circuit_depth']

        prior_dir = res_map[self.model_name]['prior']
        self.fhe_client = FHEClient(self.circuit_depth, prior_dir, self.logger)
        self.logger.info("FHEClient initialized successfully.")
    
    def key_gen(self, keys_nd_cts: dict) -> tuple[bool, dict]:
        """
        Generate the private key and public keys for the client.
        Returns True if successful, False otherwise.
        """
        try:
            sk, pub, rel, gks = self.fhe_client.generate_keys()
            keys_nd_cts['sk'] = sk
            keys_nd_cts['pub'] = pub
            keys_nd_cts['rel'] = rel
            keys_nd_cts['gks'] = gks
            self.logger.info("Client keys generated successfully.")
            return True, keys_nd_cts
        except Exception as e:
            self.logger.error(f"Key generation failed: {e}")
            return False, keys_nd_cts
    
    def send_keys(self, keys_nd_cts: dict) -> tuple[bool, dict]:
        """
        Send the public keys to the server.
        Returns True if successful, False otherwise.
        """
        try:
            if keys_nd_cts['pub'] is None or keys_nd_cts['rel'] is None or keys_nd_cts['gks'] is None:
                self.logger.warning("Keys are not generated. Key submittion aborted.")
                return False, keys_nd_cts
            pub_key, rel_key, gks_keys = keys_nd_cts['pub'], keys_nd_cts['rel'], keys_nd_cts['gks']
            keys_url = res_map[self.model_name]['keys_url']
            key_id = push_keys(keys_url, pub_key, rel_key, gks_keys)
            keys_nd_cts['key_id'] = key_id
            self.logger.info(f"Public keys sent successfully with key ID: {key_id}")
            return True, keys_nd_cts
        except Exception as e:
            self.logger.error(f"Failed to send public keys: {e}")
            return False, keys_nd_cts

    def _encrypt_img_pil(self, img: Image.Image, pub_key: bytes) -> list[bytes]:
        img_pil = img.convert("RGB")
        img_np = np.array(img_pil).transpose((2, 0, 1))  # Convert to (C, H, W)
        latent_input = self.fhe_client.encode_nd_encrypt(img_np.astype(np.float32) / 255, pub_key)
        return latent_input
    
    def _visualize_bytes(self, cts: list[bytes]) -> Image.Image:
        all_bytes = b''.join(cts)
        img_np = np.frombuffer(all_bytes, dtype=np.uint8).copy()
        side_length = int(np.sqrt(len(img_np)))
        img_np = img_np[:side_length * side_length].reshape((side_length, side_length))
        img_pil = Image.fromarray(img_np, mode='L')
        return img_pil
    
    def encrypt_image(self, img: Image.Image, keys_nd_cts: dict) -> tuple[Image.Image, dict]:
        """
        Encrypt the input image using FHE.
        Returns the encrypted image as a PIL Image.
        """
        try:
            if keys_nd_cts['pub'] is None:
                self.logger.warning("Keys are not generated. Image encryption aborted.")
                return None, keys_nd_cts
            pub_key = keys_nd_cts['pub']
            input_cts = self._encrypt_img_pil(img, pub_key)
            encrypted_img = self._visualize_bytes(input_cts)
            keys_nd_cts['input_cts'] = input_cts
            self.logger.info("Image encrypted successfully.")
            return encrypted_img, keys_nd_cts
        except Exception as e:
            self.logger.error(f"Image encryption failed: {e}")
            return None, keys_nd_cts
    
    def send_input(self, keys_nd_cts: dict) -> tuple[bool, dict]:
        """
        Send the encrypted input to the server.
        Returns True if successful, False otherwise.
        """
        try:
            if keys_nd_cts['input_cts'] is None:
                self.logger.warning("Inputs are not generated. Input submission aborted.")
                return False, keys_nd_cts
            input_cts = keys_nd_cts['input_cts']
            input_url = res_map[self.model_name]['input_url']
            input_id = push_inputs(input_url, input_cts)
            keys_nd_cts['input_id'] = input_id
            self.logger.info(f"Encrypted input sent successfully with ID: {input_id}")
            return True, keys_nd_cts
        except Exception as e:
            self.logger.error(f"Failed to send encrypted input: {e}")
            return False, keys_nd_cts

    def run_latent(self, keys_nd_cts: dict, progress=gr.Progress()) -> tuple[str, Image.Image, dict]:
        """
        Run the latent model inference on the server.
        Returns the total evaluation time as a string.
        """
        try:
            if keys_nd_cts['input_cts'] is None:
                self.logger.warning("input ID is not initialized. Inference aborted.")
                return "You have not sent the input yet. Please run the input submission first by clicking 'Send this request.'", None, keys_nd_cts
            if keys_nd_cts['key_id'] is None:
                self.logger.warning("key ID is not initialized. Inference aborted.")
                return "You have not sent the keys yet. Please run the key submission first by clicking 'Send the public keys.'", None, keys_nd_cts
            
            eval_url = res_map[self.model_name]['eval_url']
            key_id, input_id = keys_nd_cts['key_id'], keys_nd_cts['input_id']
            try:
                progress(0.2, desc="Posting request to server...")
                output_ct, eval_time = get_latent_output(eval_url, key_id, input_id)
            except HTTPError as e:
                self.logger.error(f"Failed to get output from server: {e}")
                if 'key' in e.response.text.lower():
                    return 'Inference failed due to key expiration. Please resend keys by clicking "Send the public keys."', None, keys_nd_cts
                if 'input' in e.response.text.lower():
                    return 'Inference failed due to input expiration. Please resend input by clicking "Send this request."', None, keys_nd_cts

            self.logger.info(f"Model inference completed successfully in {eval_time:.3f} seconds.")
            progress(0.9, "Visualizing output...")
            output_visualized = self._visualize_bytes([output_ct])
            keys_nd_cts['output_ct'] = output_ct
            return f"Total evaluation time: {eval_time/1000:.3f} seconds", output_visualized, keys_nd_cts
        except Exception as e:
            self.logger.error(f"Model inference failed: {e}")
            return "Inference failed due to an error.", None, keys_nd_cts
    
    def _format_output(self, output: np.ndarray) -> str:
        output = np.exp(output) / np.sum(np.exp(output), axis=0)
        top_indices = np.argsort(output)[-10:][::-1]
        top_probs = output[top_indices]
        class_names = statics.text_labels[self.model_name]
        formatted_output = "\n".join(
            f"{class_names[idx]}: {prob:.4f}" for idx, prob in zip(top_indices, top_probs)
        )
        return formatted_output
    
    def decrypt_output(self, keys_nd_cts: dict) -> str:
        """
        Decrypt the output ciphertexts using the private key.
        Returns the decrypted output as a PIL Image.
        """
        try:
            if keys_nd_cts['sk'] is None:
                self.logger.warning("Private key is not initialized. Output formatting aborted.")
                return "You have not initialized the keys yet. Please run the setup first by clicking 'Generate keys.'"
            if keys_nd_cts['output_ct'] is None:
                self.logger.warning("Output ciphertexts are not initialized. Output formatting aborted.")
                return "You have not run the inference yet. Please run the inference first by clicking 'Run Private Inference on the Server.'"
            output_ct, sk_key = keys_nd_cts['output_ct'], keys_nd_cts['sk']
            decrypted_output = self.fhe_client.decrypt_probs(output_ct, res_map[self.model_name]['n_classes'], sk_key)
            output_str = self._format_output(decrypted_output)
            self.logger.info("Output decrypted successfully.")
            return output_str
        except Exception as e:
            self.logger.error(f"Output decryption failed: {e}")
            return "Output decryption failed due to an error."

    def get_app_demo(self) -> gr.Interface:
        with gr.Blocks(analytics_enabled=False) as demo:
            keys_nd_cts = gr.State(dict(sk=None, pub=None, rel=None, gks=None, key_id=None, input_id=None, input_cts=None, output_ct=None))

            gr.Image(statics.banner_img_path, interactive=False, 
                     show_download_button=False, show_fullscreen_button=False, show_label=False, show_share_button=False)
            # ============================================
            # Cryptographic setup
            # ============================================
            gr.Markdown("## Cryptographic Setup")
            gr.Markdown(
                "Before using the demo, generate your cryptographic keys. "
                "This *one‑time* step guarantees that your data remains private "
                "throughout the FHE inference."
            )

            # Setup Step 1
            gr.Markdown("### Step 1 – Generate Keys")
            gr.Markdown("#### Notes")
            gr.Markdown(
                """
                - Key generation produces the key set required to **encrypt** your image and to run FHE inference on the server.  
                - The **private key**—needed only for decryption—remains on the client and is *never* shared.
                """
            )
            keygen_button = gr.Button("Generate keys.")
            with gr.Row():
                keygen_checkbox = gr.Checkbox(label="Keys generated", interactive=False)

            # Setup Step 2
            gr.Markdown("### Step 2 – Upload Public Keys to the Server")
            gr.Markdown("#### Notes")
            gr.Markdown(
                """
                - The server uses your **public keys** to process encrypted data.  
                - Publishing the public keys does **not** weaken privacy, because the private key stays local.  
                - This upload is also *one‑time* and applies to all later inferences.
                """
            )
            keysend_butten = gr.Button("Upload public keys")
            with gr.Row():
                keysend_checkbox = gr.Checkbox(label="Public keys uploaded.", interactive=False)
            gr.Markdown("✔️ Cryptographic setup complete. Regenerate keys only if you wish to reset the demo.")
            gr.HTML("<hr><hr>")

            # ============================================
            # Online Steps
            # ============================================
            gr.Markdown("## Private‑Inference Workflow")
            gr.Markdown(
                "You can now perform privacy‑preserving inference on the server "
                "using the keys created above."
            )

            # Online Step 1
            gr.Markdown("### Step 1 – Choose an Input Image")
            with gr.Row():
                input_image = gr.Image(
                    value=None, label="Select an image here.", height=256,
                    width=256, sources="upload", interactive=True, type='pil',
                )
                examples = gr.Examples(
                    examples=statics.examples[self.model_name], inputs=[input_image], examples_per_page=10, label="Examples to use."
                )
            
            # Online Step 2
            gr.Markdown("### Step 2 – Encode & Encrypt the Input")
            gr.Markdown("#### Notes")
            gr.Markdown(
                """
                - *Gecko* leverages trivially informative priors to embed your input with rich features while safeguarding both user privacy and model security.
                """
            )
            encrypt_button = gr.Button("Encode & encrypt")
            with gr.Row():
                encrypted_input_image = gr.Image(
                    label="Submitted User Data Binary (visualized):", 
                    interactive=False, height=256, width=256,
                )
            gr.Markdown(
                "The visualization shows ciphertexts that are computationally "
                "indistinguishable from other ciphertexts."
            )
            
            # Online Step 3
            gr.Markdown("### Step 3 – Send the Encrypted Request")
            inputsend_butten = gr.Button("Send request")
            with gr.Row():
                inputsend_checkbox = gr.Checkbox(label="Request sent.", interactive=False)

            gr.Markdown(
                "The server now holds your public keys and encrypted input. "
                "It will run its latent model without ever seeing your data."
            )

            gr.Markdown("### Step 4 – Run Private Inference on the Server")
            execute_fhe_button = gr.Button("Run Private Inference on the Server.")
            fhe_execution_time = gr.Textbox(
                label="Total inference time (pure‑FHE):", max_lines=1, interactive=False
            )
            with gr.Row():
                encrypted_output_image = gr.Image(
                    label="Received Encrypted Output Binary (visualized):", 
                    interactive=False, height=128, width=128,
                )
            gr.Markdown(
                "The model’s output is encrypted as well; only you can decrypt it with your private key. "
                "Thus the server learns *nothing* about either your input or the predictions."
            )

            gr.Markdown("### Step 5 – Decrypt the Output")
            gr.Markdown(
                "Your original input appears on the left; after decryption, "
                "the top‑10 predictions will be displayed on the right."
            )
            decrypt_button = gr.Button("Decrypt output")

            # Final input vs output display
            with gr.Row():
                original_image = gr.Image(
                    input_image.value,
                    label=f"Request:",
                    interactive=False,
                    height=256,
                    width=256,   
                )

                output_text = gr.Textbox(
                    label=f"Predictions (Top 10):", interactive=False
                )

            # ============================================
            # Click Registration
            # ============================================
            input_image.change(lambda x: x, inputs=[input_image], outputs=[original_image])

            keygen_button.click(
                self.key_gen,
                inputs=[keys_nd_cts],
                outputs=[keygen_checkbox, keys_nd_cts],
            )

            keysend_butten.click(
                self.send_keys,
                inputs=[keys_nd_cts],
                outputs=[keysend_checkbox, keys_nd_cts],
            )

            encrypt_button.click(
                self.encrypt_image,
                inputs=[input_image, keys_nd_cts],
                outputs=[encrypted_input_image, keys_nd_cts],
            )
            
            inputsend_butten.click(
                self.send_input,
                inputs=[keys_nd_cts],
                outputs=[inputsend_checkbox, keys_nd_cts],
            )

            execute_fhe_button.click(
                self.run_latent,
                inputs=[keys_nd_cts],
                outputs=[fhe_execution_time, encrypted_output_image, keys_nd_cts],
                show_progress='minimal'
            )

            decrypt_button.click(
                self.decrypt_output,
                inputs=[keys_nd_cts],
                outputs=[output_text],
            )

            gr.Markdown(
                "This app's UI design is inspired by [Zama](https://zama.ai/)'s [Concrete-ML](https://github.com/zama-ai/concrete-ml)."
            )
            return demo

if __name__ == "__main__":
    from utils import get_logger
    logger = get_logger(__file__)

    caltech_demo = DemoUserWebUI('caltech', logger)
    pets_demo = DemoUserWebUI('pets', logger)
    pn_demo = DemoUserWebUI('pn', logger)

    demo1 = caltech_demo.get_app_demo()
    demo2 = pets_demo.get_app_demo()
    demo3 = pn_demo.get_app_demo()

    tabbed_demo = gr.TabbedInterface(
        [demo1, demo2, demo3],
        ["Object Recognition (Caltech101)", "Pets Recognition (Pets)", "Chest X-Ray Diagnosis (Pneumonia)"],
        title="Gecko: Streamlined Private Inference via Trivially Informative Priors for Practical Deployment",
        analytics_enabled=False,
    )

    # Run
    tabbed_demo.launch(server_name=app_address, server_port=app_port)

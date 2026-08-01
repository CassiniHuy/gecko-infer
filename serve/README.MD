Steps to run the demo:
- At first, please make sure you have build the required shared CGO library (`binding/libgeckocrypto.so`).
- Then, put the required files in the `resources/` directory like this structure:
    ```
    ├── caltech101
    └── pn
        ├── args.json
        ├── examples
        │   ├── 0.png
        │   ├── 1.png
        ├── fcs.0.bias.npy
        ├── fcs.0.weight.npy
        └── x_prior
            ├── input_prior_params.json
            └── input_prior_params.pkl
    ```
- Run the server: `go run serve/modelserver.go`
- Run the WebUI for the client side: `python serve/client_ui.py`
app_address = '0.0.0.0'
app_port = 8989

res_map = {
    'caltech': {
        'prior': 'serve/resources/caltech101/x_prior',
        'keys_url': 'http://127.0.0.1:9898/caltech/keys',
        'input_url': 'http://127.0.0.1:9898/caltech/input',
        'eval_url': 'http://127.0.0.1:9898/caltech/eval',
        'circuit_depth': 5,
        'n_classes': 101,
    },
    'pets': {
        'prior': 'serve/resources/pets37/x_prior',
        'keys_url': 'http://127.0.0.1:9898/pets/keys',
        'input_url': 'http://127.0.0.1:9898/pets/input',
        'eval_url': 'http://127.0.0.1:9898/pets/eval',
        'circuit_depth': 5,
        'n_classes': 37,
    },
    'pn': {
        'prior': 'serve/resources/pn/x_prior',
        'keys_url': 'http://127.0.0.1:9898/pn/keys',
        'input_url': 'http://127.0.0.1:9898/pn/input',
        'eval_url': 'http://127.0.0.1:9898/pn/eval',
        'circuit_depth': 5,
        'n_classes': 2,
    }
}
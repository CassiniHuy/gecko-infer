import logging

def get_logger(
    name: str = __name__, 
    file_level: int = logging.INFO, 
    stdout_level: int = logging.DEBUG):
    formatter = logging.Formatter(
        r"%(asctime)s - %(levelname)-9s - %(filename)-8s : %(lineno)-3s line - %(message)s",
        datefmt=r"%Y-%m-%d %H:%M:%S")
    file_handler = logging.FileHandler(name + '.log')
    file_handler.setFormatter(formatter)
    file_handler.setLevel(file_level)
    stream_handler = logging.StreamHandler()
    stream_handler.setFormatter(formatter)
    stream_handler.setLevel(stdout_level)
    logger = logging.getLogger(name)
    logger.setLevel(logging.DEBUG)
    logger.addHandler(file_handler)
    logger.addHandler(stream_handler)
    return logger
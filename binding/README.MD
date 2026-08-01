# Compile the CGO code

```shell
CGO_ENABLED=1 go build -buildmode=c-shared   -o binding/libgeckocrypto.so   ./binding
```

- The workspace should be the root directory of the project
- Make sure the environment variables `CC` and `CXX` are set as the path to `gcc` and `g++`.
- It will create `libgeckocrypto.so` and `libgeckocrypto.h` in the directly `./binding`.

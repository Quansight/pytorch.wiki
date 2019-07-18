# Resources

1. https://pytorch.org/blog/a-tour-of-pytorch-internals-1/
2. https://pytorch.org/blog/a-tour-of-pytorch-internals-2/
3. http://blog.ezyang.com/2019/05/pytorch-internals/
4. https://github.com/pytorch/pytorch/blob/master/CONTRIBUTING.md
5. Libtorch => https://github.com/pytorch/pytorch/blob/master/docs/libtorch.rst 
Note: Method2 is more viable here.

# Building Extension

Setup.py ==> 
1. Cmake [Link1](https://github.com/pytorch/pytorch/blob/14ecf92d4212996937a9a1ceadd2202bd828636e/setup.py#L297)
         [Link2](https://github.com/pytorch/pytorch/blob/master/tools/setup_helpers/cmake.py)
2. Define loading extension torch._C [Link](https://github.com/pytorch/pytorch/blob/14ecf92d4212996937a9a1ceadd2202bd828636e/setup.py#L663)

# Torch C extension (bindings)
Initialization of torch._C [Link](https://github.com/pytorch/pytorch/blob/14ecf92d4212996937a9a1ceadd2202bd828636e/torch/csrc/Module.cpp#L634)
Notice the method list defined here and how methods are appended to the module [Link](https://github.com/pytorch/pytorch/blob/14ecf92d4212996937a9a1ceadd2202bd828636e/torch/csrc/Module.cpp#L615)

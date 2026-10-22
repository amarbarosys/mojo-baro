import latentos.binding as binding


def main() raises:
    var weights = List[Float32]()
    var bias = List[Float32]()
    for i in range(6):
        weights.append(Float32(i + 1))
    for i in range(2):
        bias.append(Float32(i))
    var affine = binding.AffineBinding(3, 2, weights^, bias^)
    var inputs = List[Float32]()
    for i in range(6):
        inputs.append(Float32(i + 1))
    var outputs = affine.apply(inputs, 2)
    if len(outputs) != 4 or outputs[0] != 14.0 or outputs[1] != 33.0 or outputs[2] != 32.0:
        raise Error("binding arithmetic")
    print("BINDING_SMOKE_PASS")

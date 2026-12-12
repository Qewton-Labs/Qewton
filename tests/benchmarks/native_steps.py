"""Hand-written training steps of the benchmark cases, per backend, in the
way each library runs best: torch eager (and `torch.compile` of the
model), JAX one jitted step, TensorFlow one `tf.function` with XLA.

Each builder takes the case's sizes and returns `(step, sync)`: `step()`
runs one Adam step on the GPU and returns values it computed (the loss, or
the new parameters in JAX) to wait for, `sync()` waits until the GPU is
done. The
models do the work of the Qewton models of `backend_steps.py`:

- `pinn`: FCN 2→64×3→1 (tanh), loss mean((Δu + 1)²) on new uniform points
  per step;
- `mlp`: FCN 64→1024×6→1 (ReLU), MSE on a batch gathered from data on the
  GPU;
- `fno`: FNO 2D without positional embedding and channel MLP: linear
  lifting, Fourier layers (spectral convolution with bias plus linear
  skip, GELU twice but after the last, as Qewton's FNOBlock) and a
  projection 32→64→1;
- `deeponet`: branch FCN on the 64 sensor values and trunk FCN on the
  points (128×3 each, 64 features), summed products;
- `pi-deeponet`: `deeponet` with tanh, physics-informed for the
  integrator: loss mean((du/dx - f)²) at the 64 points (f given there)
  plus 50·mean(u(x_0)²), the derivative by reverse mode through the trunk;
- `cnn`: 5 convolutions 3×3 with "same" padding, ReLU between;
- `pinn-lbfgs`: `pinn` with one L-BFGS step (`LBFGS`) instead of Adam on
  the points of the step: torch `torch.optim.LBFGS`, JAX `optax.lbfgs`
  without line search in one jitted loop (optax's two-loop recursion,
  scaled as torch's but without torch's first step of at most lr/|g|₁),
  none in TensorFlow.

torch's builders also take `graphed`: the whole step (forward, backward,
fused Adam) recorded once as a CUDA graph and replayed, the batch copied
into the graph's inputs before each replay.
"""

from __future__ import annotations

import math

import numpy as np

LR = 1e-3
#: L-BFGS of `pinn-lbfgs`: a fixed number of updates per step, so every
#: variant evaluates the loss as often: no line search, and tolerances of
#: -inf (torch's loop also stops at a direction that does not descend,
#: which new points each step make frequent).
LBFGS = {"lr": 0.01, "max_iter": 20, "history_size": 100,
         "tolerance_grad": -math.inf, "tolerance_change": -math.inf}


def _layers(sizes):
    return list(zip(sizes[:-1], sizes[1:]))


def _fcn_sizes(n_in, hidden, n_out, n_hidden):
    return [n_in] + [hidden] * n_hidden + [n_out]


# region torch


def torch_builders():
    import torch
    from torch import nn

    device = torch.device("cuda")

    def adam(model, capturable):
        # fused where it applies (real parameters), as Qewton's torch backend
        real = all(not p.is_complex() for p in model.parameters())
        return torch.optim.Adam(model.parameters(), lr=LR, fused=real, capturable=capturable)

    def fcn(sizes, activation):
        layers = []
        for i, (a, b) in enumerate(_layers(sizes)):
            layers.append(nn.Linear(a, b))
            if i < len(sizes) - 2:
                layers.append(activation())
        return nn.Sequential(*layers).to(device)

    def sync():
        torch.cuda.synchronize()

    def trainer(model, loss_of, compiled, graphed, next_batch=None):
        """`loss_of(run, *batch)` with a new batch of `next_batch()` per step."""
        optimizer = adam(model, capturable=graphed)
        run = torch.compile(model) if compiled else model

        def step(*batch):
            optimizer.zero_grad(set_to_none=True)
            loss = loss_of(run, *batch)
            loss.backward()
            optimizer.step()
            return loss.detach()

        if not graphed:
            return (lambda: step(*next_batch())) if next_batch else step, sync

        inputs = next_batch() if next_batch else []
        side = torch.cuda.Stream()
        side.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(side):  # warmup before recording, as torch's docs do
            for _ in range(3):
                step(*inputs)
        torch.cuda.current_stream().wait_stream(side)
        graph = torch.cuda.CUDAGraph()
        optimizer.zero_grad(set_to_none=True)
        with torch.cuda.graph(graph):
            loss = loss_of(run, *inputs)
            loss.backward()
            optimizer.step()

        def replay():
            if next_batch:
                with torch.no_grad():
                    for target, value in zip(inputs, next_batch()):
                        target.copy_(value)
            graph.replay()
            return loss.detach()

        return replay, sync

    def pinn(n_points, compiled, graphed=False):
        if compiled:
            raise NotImplementedError("torch.compile does not differentiate twice")
        model = fcn(_fcn_sizes(2, 64, 1, 3), nn.Tanh)

        def loss_of(run):
            x = torch.rand(n_points, 2, device=device, requires_grad=True)
            u = run(x)
            (g,) = torch.autograd.grad(u.sum(), x, create_graph=True)
            lap = sum(torch.autograd.grad(g[:, i].sum(), x, create_graph=True)[0][:, i] for i in range(2))
            return ((lap + 1.0) ** 2).mean()

        return trainer(model, loss_of, False, graphed)

    def pinn_lbfgs(n_points, compiled, graphed=False):
        if compiled or graphed:
            raise NotImplementedError("torch.compile does not differentiate twice")
        model = fcn(_fcn_sizes(2, 64, 1, 3), nn.Tanh)
        optimizer = torch.optim.LBFGS(model.parameters(), **LBFGS)

        def step():
            x = torch.rand(n_points, 2, device=device, requires_grad=True)

            def closure():
                optimizer.zero_grad(set_to_none=True)
                u = model(x)
                (g,) = torch.autograd.grad(u.sum(), x, create_graph=True)
                lap = sum(torch.autograd.grad(g[:, i].sum(), x, create_graph=True)[0][:, i] for i in range(2))
                loss = ((lap + 1.0) ** 2).mean()
                loss.backward()
                return loss

            return optimizer.step(closure).detach()

        return step, sync

    def batches(n_data, batch, *shapes):
        data = [torch.randn(n_data, *shape, device=device) for shape in shapes]
        state = {"perm": torch.randperm(n_data, device=device), "pos": 0}

        def next_batch():
            if state["pos"] + batch > n_data:
                state["perm"], state["pos"] = torch.randperm(n_data, device=device), 0
            index = state["perm"][state["pos"]: state["pos"] + batch]
            state["pos"] += batch
            return [d[index] for d in data]

        return next_batch

    def supervised(model, next_batch, compiled, graphed):
        def loss_of(run, *inputs):
            *inputs, target = inputs
            return ((run(*inputs) - target) ** 2).mean()

        return trainer(model, loss_of, compiled, graphed, next_batch)

    def mlp(n_data, batch, compiled, graphed=False):
        return supervised(fcn(_fcn_sizes(64, 1024, 1, 6), nn.ReLU), batches(n_data, batch, (64,), (1,)), compiled,
                          graphed)

    class SpectralConv(nn.Module):
        def __init__(self, channels, modes):
            super().__init__()
            self.modes = modes
            kept = (modes[0], modes[1] // 2 + 1)
            std = (2 / (2 * channels)) ** 0.5
            self.weight = nn.Parameter(std * torch.randn(channels, channels, *kept, dtype=torch.cfloat))
            self.bias = nn.Parameter(std * torch.randn(channels, 1, 1))

        def forward(self, x):
            n1, n2 = x.shape[-2:]
            spectrum = torch.fft.fftshift(torch.fft.rfft2(x, norm="forward"), dim=-2)
            m1, m2 = self.weight.shape[-2:]
            start = n1 // 2 - m1 // 2
            kept = torch.einsum("bixy,ioxy->boxy", spectrum[..., start:start + m1, :m2], self.weight)
            out = nn.functional.pad(kept, (0, n2 // 2 + 1 - m2, start, n1 - start - m1))
            out = torch.fft.irfft2(torch.fft.ifftshift(out, dim=-2), s=(n1, n2), norm="forward")
            return out + self.bias

    class FNO(nn.Module):
        def __init__(self, hidden, modes, layers):
            super().__init__()
            self.lifting = nn.Conv2d(1, hidden, 1)
            self.spectral = nn.ModuleList(SpectralConv(hidden, modes) for _ in range(layers))
            self.skips = nn.ModuleList(nn.Conv2d(hidden, hidden, 1, bias=False) for _ in range(layers))
            self.projection = nn.Sequential(nn.Conv2d(hidden, 2 * hidden, 1), nn.GELU(), nn.Conv2d(2 * hidden, 1, 1))

        def forward(self, x):
            x = self.lifting(x)
            for i, (spectral, skip) in enumerate(zip(self.spectral, self.skips)):
                x = spectral(x) + skip(x)
                if i < len(self.spectral) - 1:  # twice, as Qewton's FNOBlock (neuraloperator)
                    x = nn.functional.gelu(nn.functional.gelu(x))
            return self.projection(x)

    def fno(n_data, batch, grid, compiled, graphed=False):
        model = FNO(32, (16, 16), 4).to(device)
        return supervised(model, batches(n_data, batch, (1, grid, grid), (1, grid, grid)), compiled, graphed)

    class DeepONet(nn.Module):
        def __init__(self, sensors, activation=nn.ReLU):
            super().__init__()
            self.branch = fcn(_fcn_sizes(sensors, 128, 64, 3), activation)
            self.trunk = fcn(_fcn_sizes(1, 128, 64, 3), activation)

        def forward(self, f, x):
            return torch.einsum("bk,bpk->bp", self.branch(f), self.trunk(x))[..., None]

    def deeponet(n_data, batch, sensors, compiled, graphed=False):
        model = DeepONet(sensors).to(device)
        return supervised(model, batches(n_data, batch, (sensors,), (sensors, 1), (sensors, 1)), compiled, graphed)

    def pi_deeponet(n_data, batch, sensors, compiled, graphed=False):
        if compiled:
            raise NotImplementedError("torch.compile does not differentiate twice")
        model = DeepONet(sensors, nn.Tanh).to(device)
        next_batch = batches(n_data, batch, (sensors,), (sensors, 1))

        def loss_of(run, f, x):
            x.requires_grad_()
            u = run(f, x)
            (du,) = torch.autograd.grad(u.sum(), x, create_graph=True)
            return ((du - f[..., None]) ** 2).mean() + 50.0 * (u[:, 0] ** 2).mean()

        return trainer(model, loss_of, False, graphed, next_batch)

    def cnn(n_data, batch, grid, compiled, graphed=False):
        sizes = [3, 64, 64, 64, 64, 3]
        layers = []
        for i, (a, b) in enumerate(_layers(sizes)):
            layers.append(nn.Conv2d(a, b, 3, padding=1))
            if i < len(sizes) - 2:
                layers.append(nn.ReLU())
        model = nn.Sequential(*layers).to(device)
        return supervised(model, batches(n_data, batch, (3, grid, grid), (3, grid, grid)), compiled, graphed)

    return {"pinn": pinn, "mlp": mlp, "fno": fno, "deeponet": deeponet, "pi-deeponet": pi_deeponet, "cnn": cnn,
            "pinn-lbfgs": pinn_lbfgs}


# endregion

# region JAX


def jax_builders():
    import jax
    import jax.numpy as jnp
    import optax

    keys = iter(jax.random.split(jax.random.key(0), 1000))
    f32 = jnp.float32  # Qewton's JAX backend enables x64, so float64 would be the default

    def dense(a, b):
        bound = 1 / math.sqrt(a)
        return {"w": jax.random.uniform(next(keys), (a, b), f32, minval=-bound, maxval=bound),
                "b": jax.random.uniform(next(keys), (b,), f32, minval=-bound, maxval=bound)}

    def fcn_params(sizes):
        return [dense(a, b) for a, b in _layers(sizes)]

    def fcn(params, x, activation):
        for i, layer in enumerate(params):
            x = x @ layer["w"] + layer["b"]
            if i < len(params) - 1:
                x = activation(x)
        return x

    def sync_of(state):
        def sync():
            jax.block_until_ready(state["params"])

        return sync

    def trainer(params, loss, make_inputs):
        """`loss(params, *inputs)`; `make_inputs(key)` inside the jitted step."""
        optimizer = optax.adam(LR)
        state = {"params": params, "opt": optimizer.init(params), "key": jax.random.key(1)}

        @jax.jit
        def jitted(params, opt, key):
            key, sub = jax.random.split(key)
            value, grads = jax.value_and_grad(loss)(params, *make_inputs(sub))
            updates, opt = optimizer.update(grads, opt, params)
            return optax.apply_updates(params, updates), opt, key

        def step():
            state["params"], state["opt"], state["key"] = jitted(state["params"], state["opt"], state["key"])
            return jax.tree_util.tree_leaves(state["params"])

        return step, sync_of(state)

    def pinn(n_points, compiled):
        params = fcn_params(_fcn_sizes(2, 64, 1, 3))

        def loss(params, x):
            u = lambda p: fcn(params, p, jnp.tanh)[0]  # noqa: E731
            lap = jax.vmap(lambda p: jnp.trace(jax.hessian(u)(p)))(x)
            return jnp.mean((lap + 1.0) ** 2)

        return trainer(params, loss, lambda key: (jax.random.uniform(key, (n_points, 2), f32),))

    def pinn_lbfgs(n_points, compiled):
        params = fcn_params(_fcn_sizes(2, 64, 1, 3))

        def loss(params, x):
            u = lambda p: fcn(params, p, jnp.tanh)[0]  # noqa: E731
            lap = jax.vmap(lambda p: jnp.trace(jax.hessian(u)(p)))(x)
            return jnp.mean((lap + 1.0) ** 2)

        optimizer = optax.lbfgs(LBFGS["lr"], memory_size=LBFGS["history_size"], linesearch=None)
        state = {"params": params, "opt": optimizer.init(params), "key": jax.random.key(1)}

        @jax.jit
        def jitted(params, opt, key):
            key, sub = jax.random.split(key)
            x = jax.random.uniform(sub, (n_points, 2), f32)

            def update(_, carry):
                params, opt = carry
                grads = jax.grad(loss)(params, x)
                updates, opt = optimizer.update(grads, opt, params)
                return optax.apply_updates(params, updates), opt

            params, opt = jax.lax.fori_loop(0, LBFGS["max_iter"], update, (params, opt))
            return params, opt, key

        def step():
            state["params"], state["opt"], state["key"] = jitted(state["params"], state["opt"], state["key"])
            return jax.tree_util.tree_leaves(state["params"])

        return step, sync_of(state)

    def gathered(n_data, batch, *shapes):
        data = [jax.random.normal(next(keys), (n_data, *shape), f32) for shape in shapes]

        def make_inputs(key):
            index = jax.random.permutation(key, n_data)[:batch]
            return [d[index] for d in data]

        return make_inputs

    def supervised(params, model, make_inputs):
        def loss(params, *values):
            *inputs, target = values
            return jnp.mean((model(params, *inputs) - target) ** 2)

        return trainer(params, loss, make_inputs)

    def mlp(n_data, batch, compiled):
        params = fcn_params(_fcn_sizes(64, 1024, 1, 6))
        return supervised(params, lambda p, x: fcn(p, x, jax.nn.relu), gathered(n_data, batch, (64,), (1,)))

    def conv1(params, x):  # 1×1 convolution on (batch, channel, ...)
        out = jnp.einsum("bi...,oi->bo...", x, params["w"])
        return out + params["b"][:, None, None] if "b" in params else out

    def fno(n_data, batch, grid, compiled):
        hidden, layers, (m1, m2) = 32, 4, (16, 16)
        std = (2 / (2 * hidden)) ** 0.5

        def c1(a, b, bias=True):
            p = {"w": jax.random.normal(next(keys), (b, a), f32) / math.sqrt(a)}
            if bias:
                p["b"] = jnp.zeros(b, f32)
            return p

        params = {
            "lift": c1(1, hidden),
            "spectral": [{"w": std * (jax.random.normal(next(keys), (hidden, hidden, m1, m2 // 2 + 1), f32)
                                      + 1j * jax.random.normal(next(keys), (hidden, hidden, m1, m2 // 2 + 1), f32)),
                          "b": std * jax.random.normal(next(keys), (hidden, 1, 1), f32)} for _ in range(layers)],
            "skip": [c1(hidden, hidden, bias=False) for _ in range(layers)],
            "proj": [c1(hidden, 2 * hidden), c1(2 * hidden, 1)],
        }

        def spectral(p, x):
            n1, n2 = x.shape[-2:]
            spectrum = jnp.fft.fftshift(jnp.fft.rfft2(x, norm="forward"), axes=-2)
            k1, k2 = p["w"].shape[-2:]
            start = n1 // 2 - k1 // 2
            kept = jnp.einsum("bixy,ioxy->boxy", spectrum[..., start:start + k1, :k2], p["w"])
            out = jnp.pad(kept, ((0, 0), (0, 0), (start, n1 - start - k1), (0, n2 // 2 + 1 - k2)))
            return jnp.fft.irfft2(jnp.fft.ifftshift(out, axes=-2), s=(n1, n2), norm="forward") + p["b"]

        def model(p, x):
            x = conv1(p["lift"], x)
            for i in range(layers):
                x = spectral(p["spectral"][i], x) + conv1(p["skip"][i], x)
                if i < layers - 1:  # twice, as Qewton's FNOBlock (neuraloperator)
                    x = jax.nn.gelu(jax.nn.gelu(x, approximate=False), approximate=False)
            return conv1(p["proj"][1], jax.nn.gelu(conv1(p["proj"][0], x), approximate=False))

        return supervised(params, model, gathered(n_data, batch, (1, grid, grid), (1, grid, grid)))

    def deeponet(n_data, batch, sensors, compiled):
        params = {"branch": fcn_params(_fcn_sizes(sensors, 128, 64, 3)),
                  "trunk": fcn_params(_fcn_sizes(1, 128, 64, 3))}

        def model(p, f, x):
            branch, trunk = fcn(p["branch"], f, jax.nn.relu), fcn(p["trunk"], x, jax.nn.relu)
            return jnp.einsum("bk,bpk->bp", branch, trunk)[..., None]

        return supervised(params, model, gathered(n_data, batch, (sensors,), (sensors, 1), (sensors, 1)))

    def pi_deeponet(n_data, batch, sensors, compiled):
        params = {"branch": fcn_params(_fcn_sizes(sensors, 128, 64, 3)),
                  "trunk": fcn_params(_fcn_sizes(1, 128, 64, 3))}

        def loss(p, f, x):
            branch = fcn(p["branch"], f, jnp.tanh)
            u, vjp = jax.vjp(lambda x: jnp.einsum("bk,bpk->bp", branch, fcn(p["trunk"], x, jnp.tanh)), x)
            (du,) = vjp(jnp.ones_like(u))
            return jnp.mean((du - f[..., None]) ** 2) + 50.0 * jnp.mean(u[:, 0] ** 2)

        return trainer(params, loss, gathered(n_data, batch, (sensors,), (sensors, 1)))

    def cnn(n_data, batch, grid, compiled):
        sizes = [3, 64, 64, 64, 64, 3]
        params = [{"w": jax.random.normal(next(keys), (b, a, 3, 3), f32) / math.sqrt(9 * a), "b": jnp.zeros(b, f32)}
                  for a, b in _layers(sizes)]

        def model(p, x):
            for i, layer in enumerate(p):
                x = jax.lax.conv_general_dilated(x, layer["w"], (1, 1), "SAME") + layer["b"][:, None, None]
                if i < len(p) - 1:
                    x = jax.nn.relu(x)
            return x

        return supervised(params, model, gathered(n_data, batch, (3, grid, grid), (3, grid, grid)))

    return {"pinn": pinn, "mlp": mlp, "fno": fno, "deeponet": deeponet, "pi-deeponet": pi_deeponet, "cnn": cnn,
            "pinn-lbfgs": pinn_lbfgs}


# endregion

# region TensorFlow


def tensorflow_builders():
    import tensorflow as tf

    rng = np.random.default_rng(0)

    def variable(shape, scale):
        return tf.Variable(rng.uniform(-scale, scale, shape).astype(np.float32))

    def fcn_params(sizes):
        return [(variable((a, b), 1 / math.sqrt(a)), variable((b,), 1 / math.sqrt(a))) for a, b in _layers(sizes)]

    def fcn(params, x, activation):
        for i, (w, b) in enumerate(params):
            x = x @ w + b
            if i < len(params) - 1:
                x = activation(x)
        return x

    def flat(params):
        return tf.nest.flatten(params)

    def trainer(params, loss, make_inputs):
        variables = flat(params)
        optimizer = tf.keras.optimizers.Adam(LR)
        optimizer.build(variables)

        def run():
            inputs = make_inputs()
            with tf.GradientTape() as tape:
                value = loss(params, *inputs)
            optimizer.apply_gradients(zip(tape.gradient(value, variables), variables))
            return value

        step = tf.function(run, jit_compile=True)

        def sync():
            _ = variables[0].numpy()

        return step, sync

    def pinn(n_points, compiled):
        params = fcn_params(_fcn_sizes(2, 64, 1, 3))

        def loss(params, x):
            with tf.GradientTape(persistent=True) as outer:
                outer.watch(x)
                with tf.GradientTape() as inner:
                    inner.watch(x)
                    u = fcn(params, x, tf.tanh)
                g = inner.gradient(u, x)
                parts = [g[:, i] for i in range(2)]
            lap = sum(outer.gradient(part, x)[:, i] for i, part in enumerate(parts))
            return tf.reduce_mean((lap + 1.0) ** 2)

        return trainer(params, loss, lambda: (tf.random.uniform((n_points, 2)),))

    def gathered(n_data, batch, *shapes):
        data = [tf.constant(rng.normal(size=(n_data, *shape)).astype(np.float32)) for shape in shapes]

        def make_inputs():
            index = tf.random.shuffle(tf.range(n_data))[:batch]
            return [tf.gather(d, index) for d in data]

        return make_inputs

    def supervised(params, model, make_inputs):
        def loss(params, *values):
            *inputs, target = values
            return tf.reduce_mean((model(params, *inputs) - target) ** 2)

        return trainer(params, loss, make_inputs)

    def mlp(n_data, batch, compiled):
        params = fcn_params(_fcn_sizes(64, 1024, 1, 6))
        return supervised(params, lambda p, x: fcn(p, x, tf.nn.relu), gathered(n_data, batch, (64,), (1,)))

    def fno(n_data, batch, grid, compiled):
        # channels last: (batch, x, y, channel)
        hidden, layers, (m1, m2) = 32, 4, (16, 16)
        std = (2 / (2 * hidden)) ** 0.5
        k2 = m2 // 2 + 1

        def complex_variable():
            shape = (hidden, hidden, m1, k2)
            return (tf.Variable((std * rng.normal(size=shape)).astype(np.float32)),
                    tf.Variable((std * rng.normal(size=shape)).astype(np.float32)))

        params = {
            "lift": (variable((1, hidden), 1.0), variable((hidden,), 0.0)),
            "spectral": [(complex_variable(), variable((hidden,), std)) for _ in range(layers)],
            "skip": [variable((hidden, hidden), 1 / math.sqrt(hidden)) for _ in range(layers)],
            "proj": [(variable((hidden, 2 * hidden), 1 / math.sqrt(hidden)), variable((2 * hidden,), 0.0)),
                     (variable((2 * hidden, 1), 1 / math.sqrt(2 * hidden)), variable((1,), 0.0))],
        }

        def spectral(p, x):
            (re, im), bias = p
            n1, n2 = x.shape[1], x.shape[2]
            spectrum = tf.signal.rfft2d(tf.transpose(x, (0, 3, 1, 2))) / (n1 * n2)
            spectrum = tf.signal.fftshift(spectrum, axes=-2)
            start = n1 // 2 - m1 // 2
            kept = tf.einsum("bixy,ioxy->boxy", spectrum[..., start:start + m1, :k2], tf.complex(re, im))
            out = tf.pad(kept, ((0, 0), (0, 0), (start, n1 - start - m1), (0, n2 // 2 + 1 - k2)))
            out = tf.signal.irfft2d(tf.signal.ifftshift(out, axes=-2), fft_length=(n1, n2)) * (n1 * n2)
            return tf.transpose(out, (0, 2, 3, 1)) + bias

        def model(p, x):
            x = x @ p["lift"][0] + p["lift"][1]
            for i in range(layers):
                x = spectral(p["spectral"][i], x) + x @ p["skip"][i]
                if i < layers - 1:  # twice, as Qewton's FNOBlock (neuraloperator)
                    x = tf.nn.gelu(tf.nn.gelu(x, approximate=False), approximate=False)
            (w1, b1), (w2, b2) = p["proj"]
            return tf.nn.gelu(x @ w1 + b1, approximate=False) @ w2 + b2

        return supervised(params, model, gathered(n_data, batch, (grid, grid, 1), (grid, grid, 1)))

    def deeponet(n_data, batch, sensors, compiled):
        params = {"branch": fcn_params(_fcn_sizes(sensors, 128, 64, 3)),
                  "trunk": fcn_params(_fcn_sizes(1, 128, 64, 3))}

        def model(p, f, x):
            branch, trunk = fcn(p["branch"], f, tf.nn.relu), fcn(p["trunk"], x, tf.nn.relu)
            return tf.einsum("bk,bpk->bp", branch, trunk)[..., None]

        return supervised(params, model, gathered(n_data, batch, (sensors,), (sensors, 1), (sensors, 1)))

    def pi_deeponet(n_data, batch, sensors, compiled):
        params = {"branch": fcn_params(_fcn_sizes(sensors, 128, 64, 3)),
                  "trunk": fcn_params(_fcn_sizes(1, 128, 64, 3))}

        def loss(p, f, x):
            with tf.GradientTape() as tape:
                tape.watch(x)
                u = tf.einsum("bk,bpk->bp", fcn(p["branch"], f, tf.tanh), fcn(p["trunk"], x, tf.tanh))
            du = tape.gradient(u, x)
            return tf.reduce_mean((du - f[..., None]) ** 2) + 50.0 * tf.reduce_mean(u[:, 0] ** 2)

        return trainer(params, loss, gathered(n_data, batch, (sensors,), (sensors, 1)))

    def cnn(n_data, batch, grid, compiled):
        # channels last, TensorFlow's layout on the GPU
        sizes = [3, 64, 64, 64, 64, 3]
        params = [(variable((3, 3, a, b), 1 / math.sqrt(9 * a)), variable((b,), 0.0)) for a, b in _layers(sizes)]

        def model(p, x):
            for i, (w, b) in enumerate(p):
                x = tf.nn.conv2d(x, w, 1, "SAME") + b
                if i < len(p) - 1:
                    x = tf.nn.relu(x)
            return x

        return supervised(params, model, gathered(n_data, batch, (grid, grid, 3), (grid, grid, 3)))

    def pinn_lbfgs(n_points, compiled):
        raise NotImplementedError("TensorFlow has no native L-BFGS")

    return {"pinn": pinn, "mlp": mlp, "fno": fno, "deeponet": deeponet, "pi-deeponet": pi_deeponet, "cnn": cnn,
            "pinn-lbfgs": pinn_lbfgs}


# endregion

BUILDERS = {"torch": torch_builders, "jax": jax_builders, "tensorflow": tensorflow_builders}

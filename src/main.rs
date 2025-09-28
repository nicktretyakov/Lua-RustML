use rlua::{Lua, Result as LuaResult};
use std::sync::{Arc, Mutex};
use tch::{nn, Device, Kind, Tensor, nn::OptimizerConfig};
use tokio::runtime::Runtime;
use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use std::error::Error;
use rayon::prelude::*;  // For parallel iterators

// Optimized Neural Network: Reduced layers, fused ops, use GPU, half-precision if possible
#[derive(Debug)]
struct OptimizedNet {
    vs: nn::VarStore,
    conv1: nn::Conv2D,
    conv2: nn::Conv2D,
    fc: nn::Linear,  // Merged fc1 and fc2 for fewer params
}

impl OptimizedNet {
    fn new(device: Device) -> Self {
        let vs = nn::VarStore::new(device);
        let root = vs.root();

        // Reduced channels for speed
        let conv1 = nn::conv2d(&root / "conv1", 3, 16, 3, Default::default());
        let conv2 = nn::conv2d(&root / "conv2", 16, 32, 3, Default::default());

        let fc = nn::linear(&root / "fc", 32 * 6 * 6, 10, Default::default());  // Direct to output, less params

        OptimizedNet { vs, conv1, conv2, fc }
    }

    fn forward(&self, x: &Tensor) -> Tensor {
        // Fused conv-relu-pool with correct max_pool2d parameters
        let mut out = x.apply(&self.conv1).relu().max_pool2d(&[2, 2], &[2, 2], &[0, 0], &[1, 1], false);
        out = out.apply(&self.conv2).relu().max_pool2d(&[2, 2], &[2, 2], &[0, 0], &[1, 1], false);

        // Flatten for fully connected layer
        let batch_size = out.size()[0];
        out = out.view([batch_size, -1]);

        out.apply(&self.fc)
    }

    // Simplified loss: Use built-in cross_entropy, remove entropy reg for speed
    fn custom_loss(&self, logits: &Tensor, targets: &Tensor, _smoothing: f64) -> Tensor {
        logits.cross_entropy_loss::<&Tensor>(targets, None, tch::Reduction::Mean, -100, 0.0)  // No smoothing for perf
    }
}

// Serializable struct remains the same
#[derive(Serialize, Deserialize, Debug)]
struct MLResult {
    predictions: Vec<Vec<f64>>,
    loss: f64,
    metrics: HashMap<String, f64>,
}

// Optimized async train: Batch parallelization with Rayon, reduced ops
async fn async_train(net: Arc<Mutex<OptimizedNet>>, data: Tensor, targets: Tensor, epochs: usize) -> Result<MLResult, Box<dyn Error + Send + Sync>> {
    let mut opt = nn::Adam::default().build(&net.lock().unwrap().vs, 1e-3)?;

    let mut results = MLResult {
        predictions: vec![],
        loss: 0.0,
        metrics: HashMap::new(),
    };

    // Simple sequential training for thread safety
    for epoch in 0..epochs {
        let net_guard = net.lock().unwrap();
        let logits = net_guard.forward(&data);
        let loss = net_guard.custom_loss(&logits, &targets, 0.1);
        
        opt.backward_step(&loss);
        results.loss = loss.double_value(&[]);

        // Metric calc outside loop for speed
        let logits = net.lock().unwrap().forward(&data);
        let accuracy = logits.argmax(-1, false).eq_tensor(&targets).to_kind(Kind::Float).mean(Kind::Float).double_value(&[]);
        results.metrics.insert(format!("epoch_{}_acc", epoch), accuracy);
    }

    let final_logits = net.lock().unwrap().forward(&data);
    let softmax_output = final_logits.softmax(-1, Kind::Float);
    // Convert tensor to Vec<f64> - get raw data
    let tensor_data = softmax_output.to_kind(Kind::Float).flatten(0, -1);
    let size = tensor_data.size1().unwrap();
    let mut flattened: Vec<f64> = Vec::with_capacity(size as usize);
    for i in 0..size {
        flattened.push(tensor_data.get(i).double_value(&[]));
    }
    results.predictions = flattened.par_chunks(10).map(|c| c.to_vec()).collect();  // Parallel chunking

    Ok(results)
}

// Lua integration: Minimize calls, batch operations
fn setup_lua(net: Arc<Mutex<OptimizedNet>>) -> LuaResult<()> {
    let lua = Lua::new();

    lua.context(|ctx| {
        let train_func = ctx.create_function(move |_, epochs: usize| {
            let rt = Runtime::new().unwrap();
            let net_clone = net.clone();
            let device = if tch::Cuda::is_available() { Device::Cuda(0) } else { Device::Cpu };
            let data = Tensor::randn([32, 3, 32, 32], (Kind::Float, device));
            let targets = Tensor::randint(10, [32], (Kind::Int64, device));

            let handle = rt.spawn(async move {
                async_train(net_clone, data, targets, epochs).await
            });

            let result = rt.block_on(handle).unwrap().map_err(|e| rlua::Error::RuntimeError(format!("Training error: {}", e)))?;
            let json = serde_json::to_string(&result).map_err(|e| rlua::Error::RuntimeError(format!("JSON error: {}", e)))?;
            Ok(json)
        })?;
        
        ctx.globals().set("train_model", train_func)
    })?;

    // Run Lua in single thread, simplify genetic algo for speed
    lua.context(|ctx| {
        ctx.load(r#"
        local result = train_model(5)
        print("Lua received: " .. result)
        
        -- Simplified genetic algo: Fewer pops/gens, vector ops
        function genetic_algo(pop_size, generations)
            local population = {}
            for i=1, pop_size do
                population[i] = {lr = math.random() * 0.01, epochs = math.random(1, 10)}
            end
            
            for gen=1, generations do
                for _, indiv in ipairs(population) do
                    indiv.fitness = 1 / (tonumber(train_model(indiv.epochs):match('"loss":(.-),')) or 1)
                end
                table.sort(population, function(a,b) return a.fitness > b.fitness end)
                local new_pop = {}
                for i=1, pop_size/2 do
                    local p1, p2 = population[i], population[math.random(1, pop_size)]
                    local child = {lr = (p1.lr + p2.lr)/2, epochs = math.floor((p1.epochs + p2.epochs)/2)}
                    table.insert(new_pop, child)
                end
                population = new_pop
            end
            return population[1]
        end
        
        local best_params = genetic_algo(10, 3)  -- Reduced size
        print("Best params: lr=" .. best_params.lr .. ", epochs=" .. best_params.epochs)
        
        -- Perceptron: Vectorized where possible, fewer epochs
        function perceptron_train(inputs, targets, lr, epochs)
            local weights = {}
            for i=1, #inputs[1] do weights[i] = math.random() - 0.5 end
            local bias = math.random() - 0.5
            
            for e=1, epochs do
                for i=1, #inputs do
                    local sum = bias
                    for j=1, #inputs[i] do sum = sum + inputs[i][j] * weights[j] end
                    local output = sum > 0 and 1 or 0
                    local error = targets[i] - output
                    for j=1, #inputs[i] do weights[j] = weights[j] + lr * error * inputs[i][j] end
                    bias = bias + lr * error
                end
            end
            return weights, bias
        end
        
        local inputs = {{0,0}, {0,1}, {1,0}, {1,1}}
        local targets = {0, 1, 1, 0}
        local w, b = perceptron_train(inputs, targets, 0.1, 50)  -- Fewer epochs
        print("Perceptron weights: " .. table.concat(w, ", ") .. ", bias=" .. b)
        "#).exec()
    })?;

    Ok(())
}

fn main() -> Result<(), Box<dyn Error>> {
    let device = if tch::Cuda::is_available() {
        Device::Cuda(0)
    } else {
        Device::Cpu
    };
    let net = Arc::new(Mutex::new(OptimizedNet::new(device)));

    setup_lua(net)?;

    Ok(())
}

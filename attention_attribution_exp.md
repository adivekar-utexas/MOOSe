# Attention Attribution from Score Tokens to Instruction Spans: Detailed Walkthrough

When the model generates the score token for criterion X (say, the digit "4" after `"fluency":`), you look backwards through the attention mechanism to see which parts of the input prompt the model was "looking at" when it decided to produce that specific score. The hypothesis is that under combined prompts, the model looks at the wrong criterion's instructions when scoring a given criterion, and this misrouting causes incorrect scores.

Let me build this up from the ground level.

---

## What attention actually is in this context

A transformer generates tokens one at a time, left to right. When it's about to generate token *t*, it has already generated tokens 1 through *t−1* and has the entire input prompt before that. The attention mechanism is how the model decides which earlier tokens to "look at" when computing the next token.

At each layer, each attention head produces a set of attention weights: one weight per earlier token, summing to 1. A weight of 0.3 on token 42 means "30% of what I'm computing at this position comes from token 42's representation." These weights are computed from the query vector (derived from the current position) and key vectors (derived from all earlier positions) via dot product and softmax.

The crucial point for your experiment: when the model is at the position where it's about to emit the fluency score digit, the attention weights at that position tell you which earlier tokens the model is drawing information from to decide the score. If it's heavily attending to the fluency instruction tokens, it's reading the fluency rubric to make its decision. If it's heavily attending to the coherence instruction tokens instead, something is wrong — the model is reading the wrong rubric.

---

## The structure of the prompt and output

To understand exactly which tokens you're analyzing, let's lay out what the combined prompt looks like as a token sequence. I'll use the paper's prompt structure:

```
[Role preamble tokens]                          ← "skeleton" span
[Task description tokens]                        ← "skeleton" span  
[Output format tokens]                           ← "skeleton" span
[Fluency instruction tokens]                     ← "fluency instruction" span (~800 tokens if oracle)
[Relevance instruction tokens]                   ← "relevance instruction" span (~4 tokens if oracle)
[Coherence instruction tokens]                   ← "coherence instruction" span
[Consistency instruction tokens]                 ← "consistency instruction" span
[Source text tokens]                             ← "source text" span
[Summary text tokens]                            ← "summary" span
{"fluency": ← output format tokens
4           ← FLUENCY SCORE TOKEN (this is what you're analyzing)
, "relevance": 
3           ← RELEVANCE SCORE TOKEN
, "coherence": 
5           ← COHERENCE SCORE TOKEN  
, "consistency": 
2           ← CONSISTENCY SCORE TOKEN
}
```

The score tokens — the individual digits 4, 3, 5, 2 — are the positions you care about. At each of these positions, the model has attention weights over every earlier token in the sequence. Your experiment extracts those weights and groups them by which span each earlier token belongs to.

---

## Building the token-to-span mapping

Before you can analyze attention, you need to know which tokens in the prompt correspond to which semantic spans. This is the bookkeeping step that makes everything else work.

**Step 1: Tokenize the prompt.** Run the combined oracle prompt through Qwen3-8B's tokenizer. You get a list of token IDs and their string representations.

**Step 2: Identify span boundaries.** For each of the semantic spans (role preamble, task description, output format, fluency instruction, relevance instruction, coherence instruction, consistency instruction, source text, summary text), find the start and end token indices.

The easiest way to do this is to tokenize each span independently and then find it as a subsequence in the full tokenized prompt. Alternatively, if the prompt is constructed by concatenation (which it probably is in PromptMOO), record the character-level boundaries during prompt construction and convert them to token-level boundaries using the tokenizer's offset mapping.

**Step 3: Build a label array.** Create an array of length *T* (total tokens in the prompt + generated output so far) where each entry is a label: `"skeleton"`, `"fluency_instruction"`, `"relevance_instruction"`, `"coherence_instruction"`, `"consistency_instruction"`, `"source_text"`, `"summary"`, `"output_format"`, or `"score_token"`.

**Step 4: Find the score token positions.** In the generated output, identify the exact token positions where each criterion's score digit appears. The model generates the JSON output token by token, so `"fluency":` is several tokens, then a space, then the digit token. The digit token's position is what you need.

Here's a concrete code sketch for the mapping:

```python
from transformers import AutoTokenizer

tokenizer = AutoTokenizer.from_pretrained("Qwen/Qwen3-8B")

# Assume you have the full prompt as a string
prompt = "You are a careful, calibrated evaluator..."

# Tokenize
tokens = tokenizer.encode(prompt, return_offsets_mapping=True)
token_ids = tokens["input_ids"]
offsets = tokens["offset_mapping"]  # (start_char, end_char) per token

# Define span boundaries in character space
# These come from how PromptMOO constructs the prompt
span_boundaries = {
    "skeleton": (0, 450),           # characters 0-450
    "fluency_instr": (451, 1250),   # characters 451-1250 (long oracle rubric)
    "relevance_instr": (1251, 1280),# characters 1251-1280 (short oracle rubric)
    "coherence_instr": (1281, 1500),
    "consistency_instr": (1501, 1700),
    "source_text": (1701, 2500),
    "summary": (2501, 3000),
}

# Map each token to its span
token_labels = []
for tok_idx, (start_char, end_char) in enumerate(offsets):
    mid_char = (start_char + end_char) // 2  # use midpoint for assignment
    assigned = "unknown"
    for span_name, (span_start, span_end) in span_boundaries.items():
        if span_start <= mid_char < span_end:
            assigned = span_name
            break
    token_labels.append(assigned)
```

The exact character boundaries will depend on your specific prompt content. You'll need to inspect the actual prompt string to set these correctly. This is fiddly but not conceptually hard — it's bookkeeping.

---

## Extracting attention weights

Now the actual mechanistic measurement. You run the model on the combined prompt, generate the output (the JSON with four scores), and extract attention weights at the score token positions.

**What you're extracting.** At each layer *l* (0 through 31 for Qwen3-8B) and each attention head *h* (0 through 31, assuming 32 heads per layer), the model produces an attention weight matrix of shape (*T*, *T*) where *T* is the sequence length so far. Entry (*i*, *j*) is the attention weight from position *i* to position *j* — how much position *i* attends to position *j*. Because of causal masking, positions can only attend to earlier positions, so the matrix is lower-triangular.

You only care about specific rows of this matrix — the rows corresponding to the score token positions. So for the fluency score token at position *p_fluency*, you extract row *p_fluency* of the attention matrix at each (layer, head). This row is a vector of length *p_fluency* giving the attention weight from the fluency score position to every earlier token.

Here's how to extract this with HuggingFace:

```python
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

model = AutoModelForCausalLM.from_pretrained(
    "Qwen/Qwen3-8B",
    torch_dtype=torch.float16,
    device_map="auto",
    attn_implementation="eager"  # need eager attention for weight extraction
)
tokenizer = AutoTokenizer.from_pretrained("Qwen/Qwen3-8B")

# Prepare the full input (prompt + generated output up to the score token)
# You need to include the generated tokens up to just before each score digit
# Option 1: use teacher forcing - feed the full correct output as input
full_text = prompt + '{"fluency": 4, "relevance": 3, "coherence": 5, "consistency": 2}'
inputs = tokenizer(full_text, return_tensors="pt").to(model.device)

# Forward pass with attention output
with torch.no_grad():
    outputs = model(**inputs, output_attentions=True)

# outputs.attentions is a tuple of length num_layers
# Each element has shape (batch=1, num_heads, seq_len, seq_len)
# Extract attention at the fluency score position

# Find the position of the fluency score digit in the token sequence
# This requires knowing where "4" appears after "fluency": 
# Let's say it's at position p_fluency
fluency_score_pos = find_score_position(inputs.input_ids[0], "fluency")

# For each layer and head, get the attention from the score position
# to all earlier positions
attention_per_layer = {}
for layer_idx, layer_attn in enumerate(outputs.attentions):
    # layer_attn shape: (1, num_heads, seq_len, seq_len)
    # Extract row p_fluency for each head
    attn_from_score = layer_attn[0, :, fluency_score_pos, :fluency_score_pos+1]
    # Shape: (num_heads, p_fluency+1)
    attention_per_layer[layer_idx] = attn_from_score.cpu().numpy()
```

A note on `attn_implementation="eager"`: by default, many models use Flash Attention or SDPA, which are memory-efficient but don't return attention weights. You need to use the "eager" (standard) implementation to get the actual weights. This is slower and uses more memory but is necessary for this analysis.

An alternative approach using TransformerLens, which is cleaner:

```python
from transformer_lens import HookedTransformer

model = HookedTransformer.from_pretrained("Qwen/Qwen3-8B")

# Run with cache - this stores all intermediate activations
logits, cache = model.run_with_cache(full_text)

# Access attention patterns
# cache["blocks.{layer}.attn.hook_pattern"] has shape 
# (batch, num_heads, seq_len, seq_len)
for layer in range(model.cfg.n_layers):
    pattern = cache[f"blocks.{layer}.attn.hook_pattern"]
    attn_from_fluency_score = pattern[0, :, fluency_score_pos, :]
    # Shape: (num_heads, seq_len)
```

---

## Computing the attention metrics

Once you have the attention weights from each score position to all earlier tokens, you group them by span and compute the metrics.

### Total attention mass per criterion instruction span

For each (layer, head), sum the attention weights from the score position to all tokens within each criterion's instruction span:

```python
import numpy as np

def compute_span_attention(attn_weights, token_labels, score_pos):
    """
    attn_weights: shape (num_heads, seq_len) - attention from score_pos to all tokens
    token_labels: list of span labels for each token
    Returns: dict mapping span_name -> (num_heads,) array of total attention mass
    """
    span_names = set(token_labels[:score_pos+1])
    span_attention = {}
    
    for span in span_names:
        # Find all token positions belonging to this span
        span_mask = np.array([
            1.0 if token_labels[i] == span else 0.0 
            for i in range(score_pos + 1)
        ])
        # Sum attention weights over this span, per head
        span_attention[span] = (attn_weights[:, :score_pos+1] * span_mask).sum(axis=1)
    
    return span_attention
```

The result for a single example might look like:

```
When generating fluency score:
  Attention to fluency_instruction:     0.35  (35% of total attention)
  Attention to relevance_instruction:   0.02  (2%)
  Attention to coherence_instruction:   0.08  (8%)
  Attention to consistency_instruction: 0.05  (5%)
  Attention to source_text:             0.30  (30%)
  Attention to summary:                 0.15  (15%)
  Attention to skeleton:                0.05  (5%)
```

If the model is working correctly when scoring fluency, you'd expect the fluency instruction to get the most attention among the four instruction spans. If the model is mis-routing, you might see coherence or consistency getting more attention than fluency despite the score being for fluency.

### Attention mass per token (length-normalized)

The total-mass metric is misleading because longer spans have more tokens and therefore more opportunity to accumulate attention. If the fluency instruction is 800 tokens and the relevance instruction is 4 tokens, fluency will naturally get more total attention even if the model attends uniformly to all tokens regardless of span.

To control for this, divide the total attention mass by the number of tokens in each span:

```python
def compute_per_token_attention(span_attention, token_labels, score_pos):
    """
    Normalize span attention by number of tokens in each span.
    """
    span_token_counts = {}
    for i in range(score_pos + 1):
        label = token_labels[i]
        span_token_counts[label] = span_token_counts.get(label, 0) + 1
    
    per_token_attention = {}
    for span, total_mass in span_attention.items():
        count = span_token_counts.get(span, 1)
        per_token_attention[span] = total_mass / count
    
    return per_token_attention
```

The per-token result might look like:

```
When generating fluency score (per-token attention):
  Attention per token to fluency_instruction:     0.35 / 800 = 0.000438
  Attention per token to relevance_instruction:   0.02 / 4   = 0.005000
  Attention per token to coherence_instruction:   0.08 / 200 = 0.000400
  Attention per token to consistency_instruction: 0.05 / 150 = 0.000333
```

Now per-token attention to relevance is actually the highest — the model attends more intensely to each relevance token than to each fluency token. But in *total*, fluency still gets 35% of the attention because it has 200× more tokens. The length-asymmetry hypothesis predicts that total mass (not per-token mass) is what matters for downstream score quality, because the model integrates information proportionally to total mass regardless of how it's distributed per token.

### Attention entropy across criterion spans

How concentrated is attention across the four instruction spans? If the model correctly routes attention, it should concentrate on the currently-scored criterion. If it spreads attention across all four, it's not routing.

```python
from scipy.stats import entropy

def compute_instruction_attention_entropy(span_attention):
    """
    Compute entropy of attention distribution across the four 
    criterion instruction spans only.
    """
    criterion_spans = [
        'fluency_instr', 'relevance_instr', 
        'coherence_instr', 'consistency_instr'
    ]
    masses = np.array([span_attention.get(s, 0.0) for s in criterion_spans])
    
    # Normalize to a probability distribution
    total = masses.sum()
    if total < 1e-8:
        return np.log(4)  # maximum entropy if no attention to instructions
    probs = masses / total
    
    return entropy(probs, base=2)  # bits; max is log2(4) = 2.0
```

Interpretation of entropy values:
- **Entropy ≈ 0**: attention is concentrated on a single criterion's instruction. Clean routing.
- **Entropy ≈ 2.0** (log₂4): attention is spread uniformly across all four. No routing — the model treats all instructions equally.
- **Intermediate values** (0.5–1.5): partial routing. Some concentration on the target but significant leakage.

### Cross-criterion attention leakage

The most directly interpretable metric. When generating criterion X's score, what fraction of instruction-directed attention goes to the *correct* criterion's instruction vs. *other* criteria?

```python
def compute_leakage(span_attention, target_criterion):
    """
    Fraction of instruction attention that goes to the wrong criterion.
    """
    criterion_spans = [
        'fluency_instr', 'relevance_instr',
        'coherence_instr', 'consistency_instr'
    ]
    target_span = f"{target_criterion}_instr"
    
    total_instruction_attention = sum(
        span_attention.get(s, 0.0) for s in criterion_spans
    )
    if total_instruction_attention < 1e-8:
        return 1.0  # all attention is elsewhere; 100% "leakage" in a sense
    
    target_attention = span_attention.get(target_span, 0.0)
    leakage = 1.0 - (target_attention / total_instruction_attention)
    
    return leakage
```

A leakage of 0.0 means all instruction attention goes to the correct criterion. A leakage of 0.75 means 75% of instruction attention goes to *wrong* criteria.

---

## Aggregation: how to handle layers and heads

The raw data from the above analysis is massive: for each example, you have metrics at each (layer, head) pair — that's 32 layers × 32 heads = 1024 cells per example. You need principled ways to aggregate.

### Aggregation across heads within a layer

Three options, each revealing different things:

**Option 1: Average across all heads.** Simple but washes out the signal from the few heads that matter. Most heads attend to generic things (recent tokens, punctuation, special tokens) and aren't involved in score determination. Averaging dilutes the contribution of the few score-relevant heads.

**Option 2: Take the max across heads.** For each layer, report the metrics from the head that shows the strongest routing (lowest entropy, lowest leakage). This captures the "best-routing head" and tells you whether *any* head is doing the right thing, even if most aren't.

**Option 3: Weight heads by importance (from head ablation — the optional step b).** Zero out each head independently, measure the impact on the score, and use the impact as the weight when averaging attention across heads. This gives you attention-weighted-by-causal-importance, which is the most principled approach. It requires the head-ablation sweep described in Exp G1, which is expensive but worth it.

I'd recommend starting with option 2 (max) for a quick look and moving to option 3 (importance-weighted) for the final analysis.

### Aggregation across layers

The attention mechanism operates at every layer, but different layers serve different functions. Early layers tend to attend to local context and positional patterns; middle layers do semantic integration; late layers prepare for output. The metrics will look very different across layers.

Don't average across layers. Instead, plot each metric as a function of layer index. You're looking for specific layer ranges where routing is correct (low leakage, low entropy) vs. where it breaks down (high leakage, high entropy).

### Aggregation across examples

Average each metric across all test examples. Report the mean and standard deviation. Also produce per-example histograms — if leakage is 0.3 on average but bimodal (some examples have 0.0, others have 0.6), that's a different story than a uniform 0.3.

---

## The head ablation step (optional but highly recommended)

Most attention heads are not involved in score determination. Analyzing all 1024 heads is wasteful and the signal gets drowned in noise. The head ablation pass identifies which heads actually matter.

**Procedure.** For each (layer, head) pair, run the model with that head's output zeroed out (set its contribution to the residual stream to zero). Measure the change in the score output (logit difference or score change). Heads whose ablation causes large score changes are "score-relevant heads."

```python
def head_ablation_sweep(model, inputs, score_position, correct_score_token_id):
    """
    For each head, zero it out and measure impact on the score.
    Returns: (num_layers, num_heads) array of impact scores.
    """
    # Get baseline logits
    with torch.no_grad():
        baseline_logits = model(**inputs).logits[0, score_position]
    baseline_score_logit = baseline_logits[correct_score_token_id].item()
    
    impacts = np.zeros((model.config.num_hidden_layers, 
                         model.config.num_attention_heads))
    
    for layer in range(model.config.num_hidden_layers):
        for head in range(model.config.num_attention_heads):
            # Hook that zeros out this specific head's output
            def ablation_hook(module, input, output, layer=layer, head=head):
                # output shape: (batch, seq_len, num_heads, head_dim)
                # Zero out the specific head
                output[:, :, head, :] = 0.0
                return output
            
            # Register hook on the appropriate layer's attention output
            handle = model.model.layers[layer].self_attn.register_forward_hook(
                ablation_hook
            )
            
            with torch.no_grad():
                ablated_logits = model(**inputs).logits[0, score_position]
            ablated_score_logit = ablated_logits[correct_score_token_id].item()
            
            impacts[layer, head] = abs(
                baseline_score_logit - ablated_score_logit
            )
            
            handle.remove()
    
    return impacts
```

Note: the hook structure above is simplified. The actual implementation depends on Qwen3-8B's attention architecture — whether it uses grouped-query attention, where the head dimension is projected, etc. TransformerLens handles this abstraction much more cleanly. The above is pseudocode for the concept.

After running this sweep, keep the top 30–50 heads by impact. These are your "score-writing heads." Focus all subsequent attention analysis on these heads only.

The cost of the sweep is 1024 forward passes per example. With batching and a single A100, this takes maybe 10–20 minutes per example. Running on 10 examples is enough to identify the important heads (they're usually consistent across examples).

---

## Putting it all together: the complete analysis pipeline

Here's the full pipeline as pseudocode:

```python
# === SETUP ===

# Load model and tokenizer
model = load_qwen3_8b()
tokenizer = load_tokenizer()

# Load test examples
examples = load_summeval_test_set()  # 480 examples

# Load the oracle cherry-pick combined prompt template
combined_prompt_template = load_oracle_combined_prompt()

# For each example, construct: single-criterion prompts and combined prompt
# Record span boundaries in token space

# === STEP 1: HEAD ABLATION (run on 10 examples) ===

important_heads = []
for example in examples[:10]:
    prompt = construct_combined_prompt(combined_prompt_template, example)
    inputs = tokenize(prompt)
    
    for criterion in ["fluency", "relevance", "coherence", "consistency"]:
        score_pos = find_score_position(inputs, criterion)
        correct_token = get_correct_score_token(example, criterion)
        impacts = head_ablation_sweep(model, inputs, score_pos, correct_token)
        important_heads.append(impacts)

# Average impacts across examples and criteria
mean_impacts = np.mean(important_heads, axis=0)  # (num_layers, num_heads)
# Keep top 50 heads
top_heads = get_top_k_heads(mean_impacts, k=50)
# top_heads is a list of (layer, head) tuples

# === STEP 2: ATTENTION EXTRACTION (run on all examples) ===

results = []

for example in examples:
    # Build token-to-span mapping
    prompt = construct_combined_prompt(combined_prompt_template, example)
    inputs = tokenize(prompt)
    token_labels = build_span_mapping(inputs, combined_prompt_template)
    
    # Run model with attention output
    with torch.no_grad():
        outputs = model(**inputs, output_attentions=True)
    
    for criterion in ["fluency", "relevance", "coherence", "consistency"]:
        score_pos = find_score_position(inputs, criterion)
        
        # For each important head, extract attention from score_pos
        for layer, head in top_heads:
            attn_weights = outputs.attentions[layer][0, head, score_pos, :]
            attn_weights = attn_weights.cpu().numpy()
            
            # Compute metrics
            span_attn = compute_span_attention(
                attn_weights[np.newaxis, :], token_labels, score_pos
            )
            per_token = compute_per_token_attention(span_attn, token_labels, score_pos)
            attn_entropy = compute_instruction_attention_entropy(span_attn)
            leakage = compute_leakage(span_attn, criterion)
            
            results.append({
                "example_id": example.id,
                "criterion": criterion,
                "layer": layer,
                "head": head,
                "span_attention": span_attn,
                "per_token_attention": per_token,
                "entropy": attn_entropy,
                "leakage": leakage,
            })

# === STEP 3: ANALYSIS AND VISUALIZATION ===

df = pd.DataFrame(results)

# 1. Leakage by criterion and layer
for criterion in ["fluency", "relevance", "coherence", "consistency"]:
    criterion_df = df[df.criterion == criterion]
    # Average leakage across examples and heads, per layer
    layer_leakage = criterion_df.groupby("layer")["leakage"].mean()
    plt.plot(layer_leakage.index, layer_leakage.values, label=criterion)
plt.xlabel("Layer")
plt.ylabel("Mean attention leakage")
plt.legend()
plt.title("Cross-criterion attention leakage by layer")

# 2. Where does attention go when scoring each criterion?
# For each criterion, show the fraction of instruction attention
# going to each of the four instruction spans
for target_criterion in ["fluency", "relevance", "coherence", "consistency"]:
    target_df = df[df.criterion == target_criterion]
    # Extract span attention for criterion instruction spans only
    for source_criterion in ["fluency", "relevance", "coherence", "consistency"]:
        span_key = f"{source_criterion}_instr"
        mean_attn = target_df.apply(
            lambda r: r["span_attention"].get(span_key, 0), axis=1
        ).mean()
        print(f"  Scoring {target_criterion}, attention to {source_criterion}: {mean_attn:.3f}")

# 3. Attention entropy distribution
for criterion in ["fluency", "relevance", "coherence", "consistency"]:
    criterion_df = df[df.criterion == criterion]
    plt.hist(criterion_df["entropy"], bins=20, alpha=0.5, label=criterion)
plt.xlabel("Attention entropy (bits)")
plt.legend()
plt.title("Distribution of attention entropy across instruction spans")

# 4. Total attention mass vs. instruction length
# This is the key test of the length-asymmetry hypothesis
instruction_lengths = {
    "fluency_instr": 800,     # tokens
    "relevance_instr": 4,
    "coherence_instr": 200,
    "consistency_instr": 150,
}
# For each scoring event, plot total attention to each span vs. span length
# If the relationship is linear, attention is proportional to length
# (model doesn't route, just spreads uniformly)
```

---

## What the outputs look like and how to read them

### Output 1: The 4×4 attention routing matrix

The most important output. Rows are "which criterion's score is being generated," columns are "which criterion's instruction span is being attended to." Each cell is the fraction of instruction-directed attention.

A clean-routing matrix looks like the identity:

```
                 Attended instruction span
               fluency  relevance  coherence  consistency
Scoring:
  fluency       0.80      0.05       0.10        0.05
  relevance     0.05      0.80       0.05        0.10
  coherence     0.10      0.05       0.80        0.05
  consistency   0.05      0.10       0.05        0.80
```

A length-biased matrix looks like this:

```
                 Attended instruction span
               fluency  relevance  coherence  consistency
Scoring:
  fluency       0.60      0.02       0.25        0.13
  relevance     0.55      0.05       0.25        0.15
  coherence     0.50      0.03       0.30        0.17
  consistency   0.52      0.02       0.28        0.18
```

See the pattern? The fluency column dominates every row because the fluency instruction is ~800 tokens long, so it absorbs attention regardless of which score is being generated. The relevance column is tiny because the relevance instruction is only ~4 tokens. This would be the smoking gun for the length-asymmetry hypothesis.

A criteria-collapse matrix looks like this:

```
               fluency  relevance  coherence  consistency
  fluency       0.28      0.22       0.27        0.23
  relevance     0.26      0.24       0.28        0.22
  coherence     0.27      0.23       0.26        0.24
  consistency   0.25      0.25       0.27        0.23
```

All rows are approximately uniform — the model doesn't route attention at all. It treats all instructions equally regardless of which score it's generating. This would suggest the model has no per-criterion attention routing mechanism, and any correct scoring happens despite, not because of, attention patterns.

### Output 2: Leakage vs. layer plot

A line plot with layer on the x-axis and mean leakage on the y-axis, one line per criterion. You're looking for:

- **Low leakage at early layers, high at late layers**: attention routing starts correct but breaks down as the model processes more context. Interference enters through late-layer attention.
- **High leakage at all layers**: no routing at any depth. The model never has a strong preference for the correct instruction.
- **Low leakage at all layers**: routing is correct even in the combined prompt. If scores are still wrong despite correct routing, the problem isn't attention — it's something downstream of attention (MLP processing, etc.).
- **U-shaped leakage** (low at early and late, high in middle): the model routes correctly at input processing and output generation, but during intermediate processing it temporarily attends to other criteria. This would be consistent with the model "thinking about all criteria" during reasoning but correctly focusing at decision time.

### Output 3: Per-token attention vs. instruction length scatter plot

Plot instruction length (x-axis) vs. total attention mass to that instruction (y-axis), with each point being one (criterion instruction, example) pair. If the relationship is strongly linear (R² ≈ 1), attention is purely proportional to length and the model isn't routing at all — it just spreads attention uniformly across tokens. If the relationship is absent or nonlinear, the model is doing content-based routing that isn't driven by length.

This is the single most informative plot for the length-asymmetry hypothesis. A strong linear relationship is direct evidence that the combined prompt's interference is caused by length asymmetry rather than content interaction.

---

## Comparing across prompt conditions (the optional step c)

Running the same analysis on three prompt conditions gives you a complete picture:

**Condition 1: Single-criterion prompt.** Each prompt contains only one criterion's rubric. The attention routing matrix should be trivially concentrated on the one instruction span present. This is your "best possible routing" baseline.

**Condition 2: Combined prompt with original lengths.** The oracle combined prompt from §5.2 with the ~800-word fluency instruction and ~4-word relevance instruction. This is where you expect to see length-biased routing.

**Condition 3: Combined prompt with length-normalized instructions.** All four instructions compressed/expanded to the same token count (~150 tokens each). If the length-asymmetry hypothesis is correct, this condition should show routing much closer to condition 1 (or at least a routing matrix closer to the identity), because the uniform length removes the length-based bias.

The comparison between conditions 2 and 3 directly tests the length hypothesis at the mechanistic level. If condition 3's routing matrix is cleaner than condition 2's (lower leakage, lower entropy), the length hypothesis is confirmed at the attention level. If they're the same, length isn't the mechanism and the hypothesis is wrong.

---

## What this experiment tells you that others don't

**First**, it directly tests the length-asymmetry hypothesis at the activation level. Other experiments (Exp 1.1 length-normalization ablation) test the hypothesis behaviorally by measuring score change. This experiment tells you *why* the score changes — because attention is being pulled to the wrong instruction by length. The behavioral result tells you "what happens"; the attention result tells you "what mechanism causes it."

**Second**, it produces the 4×4 routing matrix, which is an immediately interpretable summary of the model's behavior. Reviewers can look at it and see at a glance whether routing is clean or broken and in what direction. This kind of concrete, visual evidence is what makes mechanistic papers persuasive.

**Third**, it identifies specific heads that mis-route (from the head ablation step). This is actionable for solutions — if heads 23 and 27 in layer 18 are the ones that attend to fluency instead of relevance, you can propose head-specific interventions (masking, ablation, or fine-tuning) as targeted fixes. No other experiment gives you this level of mechanistic specificity.

---

The head ablation step is the most expensive single piece but is also the most valuable — without it, you're analyzing noise from irrelevant heads. If you skip it and just analyze all heads (using max-across-heads or average-across-heads), you save a day but get noisier results.

This experiment pairs naturally with activation patching (Exp G2) and probing (Exp F1) because all three need the same forward passes through the model on the same examples under the same conditions. If you run them together, you collect activations and attention in one pass and reuse them across experiments.


# How the attention attribution experiment differs across modes

SSS → loss=separate, gradient=separate, optimizer=separate

SSC → loss=separate, gradient=separate, optimizer=combine (default) 

SCC → loss=separate, gradient=combine, optimizer=combine 

CCC → loss=combine, gradient=combine, optimizer=combine


This question exposes something important about the experiment's scope. The attention attribution experiment as I described it targets the **task model at inference time** — Qwen3-8B scoring test examples with an optimized prompt. But the same technique can also be applied to the **gradient LLM at optimization time** — the model that generates textual gradients from losses. These are two different applications of the same technique, and the decomposition modes affect them in fundamentally different ways.

Let me walk through both.

---

## Application 1: Attention analysis on the task model (inference time)

This is the experiment as originally described. The task model receives a combined multi-criteria prompt and generates scores for all four criteria. You analyze which instruction spans the model attends to when generating each criterion's score.

### What varies across modes at inference time

The decomposition modes affect the **optimization process**, not the inference-time prompt structure. At inference time, all modes produce a prompt with the same structural layout:

```
[Skeleton]
[Fluency instruction]
[Relevance instruction]  
[Coherence instruction]
[Consistency instruction]
[Source text]
[Summary]
{"fluency": _, "relevance": _, "coherence": _, "consistency": _}
```

The structure is identical across modes. What differs is the **content and length of the per-criterion instructions** that optimization produced. Each mode's optimization trajectory produces different final instructions for each criterion:

**SINGLE-TASK produces** instructions that were each optimized independently with no cross-criterion interaction. These tend to be highly specific to their criterion and can have extreme length variation — the paper reports fluency expanding to ~800 words while relevance stays at ~4 words. This is where the length-asymmetry problem is most severe because each instruction was optimized without awareness of the others' lengths.

**SSS produces** instructions from per-task optimization within a multi-task framework but with no stage-level combination. The instructions are still criterion-specific (because gradient and optimizer both operate per-task) but may differ from SINGLE-TASK because the optimization trajectory starts from a shared initial prompt and runs for fewer effective steps.

**SSC produces** instructions where the gradient was per-task but the optimizer saw all four gradients jointly and produced all four instructions in one call. The optimizer may implicitly balance instruction lengths because it can see all four and has a finite output budget. SSC instructions may therefore have less extreme length asymmetry than SINGLE-TASK.

**SCC produces** instructions where the gradient was combined (a single diluted gradient text) and the optimizer was combined. The instructions are likely more generic because the gradient signal feeding into them was diluted. They may also be more length-balanced because diluted gradients don't strongly push any single criterion's instruction to grow.

**CCC produces** the most generic instructions because every stage was combined. These instructions may be the shortest and most uniform because the entire pipeline lacked criterion-specific pressure to expand any instruction.

### How to run the experiment across modes

For each mode, take the optimized prompt at the best step (or at step 12, or at the step that showed the most interesting behavior). Run the task model on the test set with that prompt and extract attention patterns as described. This gives you one set of attention measurements per mode.

The comparisons you'd make:

**Comparison 1: Attention routing quality vs. instruction specificity.** SINGLE-TASK prompts have the most specific instructions but possibly the worst attention routing (because of length asymmetry). CCC prompts have the most generic instructions but possibly better routing (because instructions are more uniform in length). If CCC prompts show better routing but worse scores, that would mean routing isn't the bottleneck — instruction quality is. If SINGLE-TASK shows worse routing and worse combined-prompt scores, routing is part of the problem.

**Comparison 2: The 4×4 routing matrix shape across modes.** For each mode, compute the 4×4 matrix of "when scoring criterion X, what fraction of instruction attention goes to each criterion's instruction." Under SINGLE-TASK, you'd expect a strongly column-biased matrix (fluency column dominates because fluency instruction is longest). Under CCC, you'd expect a more uniform matrix (instructions are more equal in length). Under SSC, somewhere in between. This directly tests whether attention routing correlates with instruction length asymmetry.

**Comparison 3: Leakage vs. downstream Spearman.** For each mode, correlate attention leakage with per-criterion Spearman ρ. If leakage explains Spearman degradation across modes, attention routing is the mechanism. If leakage varies but Spearman doesn't (or vice versa), other factors dominate.

**Comparison 4: Length-normalized attention across modes.** Compute per-token attention (attention mass divided by instruction token count) for each mode. If per-token attention is uniform across modes and criteria — meaning the model always attends proportionally to length regardless of how the instructions were produced — then length is the universal mechanism and instruction content doesn't matter for routing. If per-token attention varies by criterion or mode, content-based routing is happening.

### What this comparison tells you

The cross-mode comparison isolates the effect of **instruction content and length** on attention routing. Within a single mode, you can't tell whether bad routing is caused by the instruction being long, or by the instruction's content being generic, or by some interaction between the two. Across modes, you can decompose this:

- If SINGLE-TASK (long + specific) and CCC (short + generic) both show poor routing but for different reasons (SINGLE-TASK: length bias; CCC: no useful content to route to), you've shown that the two failure modes are different at the mechanistic level even though they both produce bad scores.
- If SSC (specific + moderately length-balanced) shows good routing and good scores, you've identified the sweet spot where optimization and inference interact well.

### What to actually do

Run the attention analysis on prompts from three modes: SINGLE-TASK (the extreme length-asymmetry case), SSC (the default that balances per-task gradients with combined optimization), and CCC (the fully combined case with the most generic instructions). These three span the range and are sufficient to draw conclusions. Adding SSS and SCC gives you finer resolution but the marginal information may not justify the compute.

For each mode, use the same test examples so the comparison is paired. Report the 4×4 routing matrix, leakage statistics, and attention entropy for each mode side by side.

---

## Application 2: Attention analysis on the gradient LLM (optimization time)

This is the more novel application and the one where the decomposition modes create fundamentally different experimental conditions. The gradient LLM receives loss texts as input and generates a gradient text as output. When the gradient LLM operates in combined mode (SCC, CCC), it receives losses from multiple criteria and must produce either a combined gradient (SCC, CCC) or per-criterion gradients (SSS, SSC). The attention patterns during this generation reveal *how* the gradient LLM processes multi-criteria losses and *why* it produces diluted output.

### What the gradient LLM sees in each mode

This is where the modes create genuinely different inputs and outputs for the attention analysis:

**SSS and SSC: The gradient LLM sees one criterion's losses at a time.** Each call to the gradient LLM contains losses for a single criterion:

```
[Gradient LLM system prompt]
[Losses for fluency only]
→ generates: [Gradient text for fluency only]
```

There are four separate calls, one per criterion. The attention analysis here is simple and serves as a baseline — the model attends to fluency losses and produces a fluency-specific gradient. No cross-criterion attention is possible because there's only one criterion in the context.

**SCC: The gradient LLM sees all four criteria's losses (separately computed) in one call.** The input looks like:

```
[Gradient LLM system prompt]
[Losses for fluency]        ← "fluency loss" span
[Losses for relevance]      ← "relevance loss" span
[Losses for coherence]      ← "coherence loss" span
[Losses for consistency]    ← "consistency loss" span
→ generates: [Single combined gradient text]
```

The gradient LLM must read all four sets of losses and produce one combined gradient. The attention analysis here is directly informative about **gradient dilution**: when the model is generating the part of the gradient that addresses fluency, which loss span does it attend to? If it attends primarily to the fluency losses, it's doing per-criterion aggregation internally even though its output is combined. If it attends to all losses uniformly, it's mixing information and producing a diluted gradient.

**CCC: The gradient LLM sees a single combined loss text.** The input looks like:

```
[Gradient LLM system prompt]
[Combined loss text covering all criteria]
→ generates: [Single combined gradient text]
```

There are no separate per-criterion spans in the input because the loss LLM already combined everything into one text. The attention analysis here is harder to interpret for per-criterion routing because the input isn't structured by criterion. But you can still analyze attention patterns — for example, whether the gradient LLM attends to specific sentences in the combined loss that happen to discuss fluency vs. consistency.

### How to run the attention experiment on the gradient LLM

The key challenge is that the gradient LLM is Qwen3-235B-A22B, which is too large for attention extraction on standard hardware. Two options:

**Option A: Use the smaller proxy model from Exp 0.2.** If dilution replicates with Qwen3-8B as the gradient LLM, use that for attention analysis. You'll lose scale fidelity but gain mechanistic access.

**Option B: If you're using an API (not running the model locally), you can't extract attention weights.** In this case, skip the gradient-LLM attention analysis and focus on the task-model analysis.

Assuming you have a tractable gradient LLM, the experiment proceeds like this:

**Step 1: Build token-to-criterion mapping for the gradient LLM's input.** In SCC mode, the gradient LLM receives four per-task loss texts concatenated. Label each input token by which criterion's losses it belongs to. This is the same mapping exercise as for the task model, but on a different prompt.

**Step 2: Identify criterion-relevant output positions.** In the gradient's output text, identify which tokens address which criterion. This is harder than for the task model (where score positions are clearly marked by JSON keys). You have two approaches:

- If the gradient is structurally segmented (from Exp A4), use the segment boundaries.
- If it's not segmented, use the sliding-window probe from Exp C1 to classify each output sentence by criterion, then use those classifications as the output-side labels.

**Step 3: Extract attention from criterion-relevant output tokens back to criterion-specific input spans.** For each output token that addresses criterion X (as identified in step 2), extract the attention weights from that token back to all input tokens. Group by input criterion span.

**Step 4: Compute the same metrics as for the task model.** The 4×4 routing matrix (when generating content about criterion X, what fraction of loss-directed attention goes to criterion X's losses?), leakage, entropy, per-token attention.

### What differs from the task-model analysis

Several important differences:

**The input structure is fundamentally different across modes.** For the task model, the input structure is the same regardless of mode (same prompt layout). For the gradient LLM, the input structure is literally different: SCC gets four separate loss sections, CCC gets one combined loss text. This means you can't directly compare the 4×4 routing matrices across SCC and CCC because the input spans are defined differently. You can compare SSS/SSC (baseline, per-criterion input/output) to SCC (per-criterion input, combined output) to test whether the output-side combination causes routing problems even with clean per-criterion input.

**The output alignment problem is harder.** For the task model, you know exactly where each score token is (it's in a JSON with explicit keys). For the gradient LLM, the output is free-form text and you need to figure out which output tokens are "about" which criterion. This introduces noise and requires the probe from Exp C1 or the structural analysis from Exp A4. The quality of your output-side labeling directly affects the quality of the attention analysis.

**The generative dynamics are different.** The task model generates a short structured output (a JSON with four integers). The gradient LLM generates a long free-form text (maybe 200–500 tokens of instruction edits). In the task model, each score token is a single decision point. In the gradient LLM, "addressing criterion X" is spread across many tokens. This means the attention analysis on the gradient LLM is more diffuse — you're averaging over many tokens rather than analyzing single decision points.

**The causal interpretation is different.** For the task model, the attention-to-score connection is immediate: the model attends to instruction spans and produces a score in the same forward pass. For the gradient LLM, the attention-to-gradient connection is also immediate, but the gradient then feeds into the optimizer which then feeds into the next step's prompt. The gradient LLM's attention patterns have an *indirect* causal effect on downstream scores, mediated by the optimizer stage. This makes the causal claims weaker than for the task model.

### The SCC mode is the most informative for gradient-LLM attention analysis

SCC is the sweet spot for this analysis because the gradient LLM's input has clean per-criterion structure (the four per-task losses are separate) but the output is a single combined text. This means:

- You can cleanly define input-side criterion spans (each loss section is labeled).
- The output is where dilution might happen (the gradient LLM must aggregate four inputs into one output).
- The attention patterns from output tokens to input tokens reveal the aggregation mechanism.

The key question for SCC: **when the gradient LLM is writing the part of the gradient that mentions fluency, does it attend to the fluency losses? Or does it attend to all losses uniformly?**

If the gradient LLM attends to fluency losses when writing about fluency, it's doing internal per-criterion routing and the combined output is well-organized. The problem might be downstream (the optimizer or the format of the combined gradient).

If the gradient LLM attends to all losses uniformly when writing about any criterion, it's performing genuine aggregation without per-criterion routing. This is the mechanistic signature of gradient dilution: the model isn't selectively using the relevant losses for each criterion's gradient content.

### The CCC mode is harder but still informative

In CCC, the input is a single combined loss text with no clean per-criterion boundaries. You can't build a clean token-to-criterion mapping because the loss LLM already mixed everything together. However, you can still do a coarser analysis:

- Use keyword matching to identify which sentences in the combined loss text discuss which criterion (look for criterion names, criterion-specific vocabulary from the lexicon in Exp C3).
- Label input tokens by their likely criterion association (fuzzy, imperfect, but better than nothing).
- Compute attention from gradient output tokens to these roughly-labeled input spans.

The comparison between SCC and CCC attention patterns is informative: if SCC shows clean per-criterion routing (fluency output attends to fluency losses) but CCC shows diffuse routing, the combined loss input is the culprit — it destroys the structural cues that enable per-criterion routing. This would directly demonstrate how loss-stage combination propagates into gradient-stage dilution.

---

## Application 3: Attention analysis on the optimizer LLM

The optimizer LLM receives gradient text(s) and the current prompt, then produces updated per-criterion instructions. In SSS mode, it receives one gradient and rewrites one instruction. In SSC mode, it receives all four per-criterion gradients and rewrites all four instructions in one call. In SCC and CCC, it receives one combined gradient and rewrites all four instructions.

The attention analysis on the optimizer can test: **when the optimizer is rewriting criterion X's instruction, does it attend to the part of the gradient that addresses criterion X?**

This is the test for the optimizer stage's contribution to dilution (Exp A3). The decomposition modes create the following conditions:

**SSS optimizer**: receives one gradient, rewrites one instruction. Attention is trivially focused — there's only one gradient and one instruction. Baseline.

**SSC optimizer**: receives four per-criterion gradients (cleanly labeled) and rewrites all four instructions. The attention analysis here is directly analogous to the task-model analysis: does the model attend to fluency's gradient when rewriting the fluency instruction, or does it attend to all gradients uniformly? This tests whether the combined optimizer introduces cross-criterion content leakage.

**SCC/CCC optimizer**: receives one combined gradient and rewrites all four instructions. The attention analysis tests: does the model extract criterion-specific information from the combined gradient when rewriting each instruction, or does it use the same generic information for all four instructions?

The SSC case is the most informative because the input has clean per-criterion labels (four separate gradient texts), so you can build a clean routing matrix. It's the optimizer analogue of the SCC gradient-LLM analysis.

---

## Summary: what each mode gives you at each pipeline stage

Here's how the attention analysis maps across modes and pipeline stages:

### Task model (inference time)

| Mode | Prompt structure | What attention analysis reveals |
|---|---|---|
| All modes | Same layout, different instruction content/length | How instruction properties (from each mode's optimization) affect attention routing at score generation |
| SINGLE-TASK | Most specific, most length-asymmetric | Worst-case length bias; baseline for best instruction quality |
| SSC | Moderately specific, moderate length balance | Whether combined optimization produces more routing-friendly instructions |
| CCC | Most generic, most length-balanced | Whether generic-but-balanced instructions route better than specific-but-asymmetric |

**Key comparison**: SINGLE-TASK vs. CCC reveals the tradeoff between instruction quality and attention routing. The modes in between (SSC, SCC) reveal where the sweet spot is.

### Gradient LLM (optimization time)

| Mode | Input structure | Output structure | What attention analysis reveals |
|---|---|---|---|
| SSS/SSC | One criterion's losses | One criterion's gradient | Baseline; trivial routing (only one criterion in context) |
| SCC | Four separate loss sections | One combined gradient | Whether gradient LLM routes to correct losses when writing about each criterion |
| CCC | One combined loss text | One combined gradient | Whether combined-loss input destroys routing cues |

**Key comparison**: SCC is the primary diagnostic. SSS/SSC is the clean baseline. CCC shows whether input-side combination makes things worse beyond what output-side combination already does.

### Optimizer LLM (optimization time)

| Mode | Input structure | Output structure | What attention analysis reveals |
|---|---|---|---|
| SSS | One gradient | One instruction | Baseline; trivial routing |
| SSC | Four separate gradients | Four instructions (one call) | Whether optimizer routes to correct gradient when rewriting each instruction |
| SCC/CCC | One combined gradient | Four instructions (one call) | Whether optimizer extracts per-criterion signal from combined gradient |

**Key comparison**: SSC is the primary diagnostic because its input is cleanly per-criterion (enabling clean routing analysis) but its output is combined (testing whether the combined-output requirement causes routing problems).

---

## Practical recommendation for running across modes

Don't try to run the full attention analysis on every mode at every pipeline stage. The most informative combinations are:

**Priority 1: Task model with SINGLE-TASK vs. CCC prompts.** This is the extreme comparison — most length-asymmetric vs. most length-balanced instructions. If the routing matrices are dramatically different, length asymmetry is mechanistically confirmed at the attention level.

**Priority 2: Gradient LLM in SCC mode.** This is the cleanest condition for studying how the gradient LLM aggregates multi-criteria losses, because the input is per-criterion (enabling clean span labeling) but the output is combined (where dilution is observed).

**Priority 3: Optimizer LLM in SSC mode.** Tests whether the optimizer stage introduces cross-criterion content leakage when rewriting instructions.

These three analyses together give you attention-level evidence for each pipeline stage's contribution to dilution, directly complementing the behavioral pipeline-stage decomposition in Group A experiments.

Everything beyond these three is diminishing returns. Adding SSS as a baseline for each pipeline stage is cheap if you have the infrastructure, and adding the full set of modes for the task-model analysis is moderately cheap. But the gradient-LLM and optimizer-LLM analyses are expensive (you need to reconstruct intermediate optimization states and run forward passes with attention extraction), so prioritize the modes that give you the most information.
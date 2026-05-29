# Visual Anagrams with Stable Diffusion XL (SDXL)

## Project Overview

This project generates **visual anagrams** using **Stable Diffusion XL (SDXL)**.

A visual anagram is a single image that appears to represent one concept when viewed normally and a different image when viewed after being flipped vertically.

Instead of generating two separate images, this implementation modifies the SDXL denoising process so that the same latent representation is guided simultaneously by two prompts:

* **Prompt 1:** Image viewed normally
* **Prompt 2:** Image viewed after a vertical flip

The result is a single image that supports two different interpretations depending on orientation.

---

## Example

```text
Normal Orientation  -> "a duck"
Flipped Orientation -> "a rabbit"
```

The same generated image must satisfy both prompt conditions simultaneously.

## Methodology

### 1. Encode Two Prompts

Each prompt is encoded separately using SDXL's text encoders:

```python
prompt1 = "a duck"
prompt2 = "a rabbit"
```

The notebook prepares:

* Prompt embeddings
* Negative prompt embeddings
* Pooled embeddings
* SDXL time-conditioning IDs

for both prompts.

---

### 2. Initialize Latent Noise

Generation begins from random Gaussian noise:

```python
latents = torch.randn(...)
```

This latent tensor is progressively denoised during diffusion sampling.

---

### 3. Predict Noise for the Upright Image

For the current latent:

```python
epsilon1 =
UNet(latents, prompt1)
```

Classifier-Free Guidance (CFG) is applied to strengthen prompt conditioning.

---

### 4. Predict Noise for the Flipped Image

The latent is vertically flipped:

```python
flipped_latents =
flip(latents)
```

The second prompt is evaluated on this transformed latent:

```python
epsilon2 =
UNet(flipped_latents, prompt2)
```

The resulting noise prediction is then flipped back.

---

### 5. Combine Both Predictions

The two predictions are averaged:

```python
epsilon =
(epsilon1 + flip(epsilon2)) / 2
```

This creates a denoising direction that partially satisfies both prompt objectives.

---

### 6. Perform DDIM Update

The averaged prediction is passed into the DDIM scheduler:

```python
latents =
scheduler.step(...)
```

The process repeats for all denoising timesteps.

---

### 7. Decode the Final Latents

After denoising completes:

```python
image =
VAE.decode(latents)
```

The image is then displayed both upright and vertically flipped.

---

## Project Structure

```text
project/
│
├── visual_anagrams_sdxl.ipynb
│
├── requirements.txt
│
└── README.md
```

---


## Experimental Prompt Pairs

The notebook includes several prompt combinations:

```python
("a duck", "a rabbit")

("a cartoon boat", "a cartoon fish")

("forested mountains", "a crocodile")

("painting of a truck", "painting of a deer")
```

Different prompt pairs produce varying levels of visual ambiguity and illusion quality.



## What This Project Taught Me

This project helped me understand diffusion models as systems that can be guided by manipulating noise predictions during sampling.

The goal was to generate a visual anagram: an image that looks like one prompt normally, but looks like another prompt after being vertically flipped.

This made me think of diffusion sampling not just as “generate an image from a prompt,” but as an iterative process where the noise estimate can be modified at each step.

---

### 1. Diffusion Sampling Uses Repeated Noise Estimates

At each denoising step, the diffusion model predicts a noise estimate:

$$
\epsilon_{\theta}(x_t,t,prompt)
$$

This prediction tells the scheduler how to update the noisy latent \(x_t\) toward a cleaner image.

Normally, one prompt gives one noise estimate.

In this project, I used two prompts and combined their noise estimates.

---

### 2. The Flip Transformation Creates the Anagram Constraint

The key trick is that the second prompt is evaluated on the flipped version of the latent.

Let \(F(\cdot)\) represent a vertical flip.

For prompt 1:

$$
\epsilon_1 =
\epsilon_{\theta}(x_t,t,p_1)
$$

For prompt 2, the model sees the flipped latent:

$$
\epsilon_2 =
\epsilon_{\theta}(F(x_t),t,p_2)
$$

Then the second estimate is flipped back:

$$
F^{-1}(\epsilon_2)
$$

Since a vertical flip is its own inverse:

$$
F^{-1} = F
$$

the combined estimate is:

$$
\epsilon =
\frac{1}{2}
\left(
\epsilon_1 + F(\epsilon_2)
\right)
$$

This averaged noise estimate is used for the denoising step.
___

### 3. Why Averaging Noise Estimates Works

The noise estimate controls the direction of the next denoising step.

If I average two noise estimates, I am asking the sampler to move in a direction that partially satisfies both objectives.

Conceptually:

```text
denoising direction = prompt 1 direction + flipped prompt 2 direction
```
This does not guarantee a perfect illusion, but it gives the model a way to compromise between two visual constraints.


---

### 5. Real-World Lesson

The main lesson is that generative models are not only trained systems. They are also sampling systems.

A lot of control can come from modifying the sampling process itself.

This project helped me understand diffusion models as iterative optimisation-like systems where each denoising step can be guided, transformed, or combined with other objectives.

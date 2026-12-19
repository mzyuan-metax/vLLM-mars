---
hide:
  - navigation
  - toc
---

# Welcome to vLLM-mars

<figure markdown="span">
  ![](./assets/logos/vllm-mars-logo.png){ align="center" alt="vLLM Light" class="logo-light" width="60%" }
  <!-- ![](./assets/logos/vllm-logo-text-dark.png){ align="center" alt="vLLM Dark" class="logo-dark" width="60%" } -->
</figure>

<p style="text-align:center">
<strong>mars Hardware Backend Plugin
</strong>
</p>

<p style="text-align:center">
<script async defer src="https://buttons.github.io/buttons.js"></script>
<a class="github-button" href="https://github.com/mars-HPCC/vLLM-mars" data-show-count="true" data-size="large" aria-label="Star">Star</a>
<a class="github-button" href="https://github.com/mars-HPCC/vLLM-mars/subscription" data-show-count="true" data-icon="octicon-eye" data-size="large" aria-label="Watch">Watch</a>
<a class="github-button" href="https://github.com/mars-HPCC/vLLM-mars/fork" data-show-count="true" data-icon="octicon-repo-forked" data-size="large" aria-label="Fork">Fork</a>
</p>

vLLM mars is a hardware plugin for running vLLM seamlessly on mars GPU, which is a cuda_alike backend and provided near-native CUDA experiences on mars Hardware with [*HPCC*](https://www.mars-tech.com/en/goods/platform.html?cid=4).

It is the recommended approach for supporting the mars backend within the vLLM community.

The plugin follows the vLLM plugin RFCs by default:

- [[RFC]: Hardware pluggable](https://github.com/vllm-project/vllm/issues/11162)
- [[RFC]: Enhancing vLLM Plugin Architecture](https://github.com/vllm-project/vllm/issues/19161)

Which ensured the hardware features and functionality support on integration of the mars GPU with vLLM.

# Mobilint SDK Tutorial

<!-- markdownlint-disable MD033 -->
<div align="center">
<p>
<a href="https://www.mobilint.com/" target="_blank">
<img src="./assets/Mobilint_Logo.png" alt="Mobilint Logo" width="60%">
</a>
</p>
</div>
<!-- markdownlint-enable MD033 -->

[![GitHub clones](https://img.shields.io/endpoint?url=https%3A%2F%2Fraw.githubusercontent.com%2Fmobilint%2Fmblt-sdk-tutorial%2Fbadges%2F.github%2Fbadges%2Fclones.json)](https://github.com/mobilint/mblt-sdk-tutorial/graphs/traffic)

This repository provides examples and explanations to help users easily get started with the Mobilint SDK qb, which includes the compiler (qbcompiler) and the runtime software (qbruntime) library.

Models converted using the compiler can be executed on the Mobilint NPU through the runtime. When properly configured, this workflow enables models to achieve faster inference performance while maintaining the original model’s accuracy.

## Before you start

Before getting started, ensure that you have access to a Mobilint NPU.
If you don’t have one, please contact [us](mailto:contact@mobilint.com) to discuss evaluation options for your AI application.

The SDK is distributed through the [Mobilint Download Center](https://dl.mobilint.com/). Please sign up for an account before downloading the SDK.

## Supported Devices

Mobilint SDK qb supports the following devices:

- **ARIES**
- **REGULUS**

Both devices use qbcompiler and qbruntime, providing the same workflow for model compilation and inference.
For device-specific setup, refer to the [compiler](compilation/README.md) and [runtime](runtime/README.md) tutorials.

## Overview

<!-- markdownlint-disable MD033 -->
<div align="center">
<img src="./assets/Compiler.avif" width="45%", alt="Compiler Diagram">
<img src="./assets/Runtime.avif" width="45%", alt="Runtime Diagram">
</div>
<!-- markdownlint-enable MD033 -->

Mobilint [SDK qb](https://www.mobilint.com/sdk-qb) consists of two main components: the [compiler](compilation/README.md) and the [runtime](runtime/README.md).

The Mobilint qbcompiler converts models from popular deep learning frameworks into the Mobilint eXeQutable (MXQ) format.
Using a pre-trained model and a calibration dataset, the compiler parses, quantizes, and optimizes the model for execution on the Mobilint NPU.

The Mobilint qbruntime enables execution of the compiled MXQ models on the NPU.
Using the runtime library, you can integrate your compiled MXQ models into real-world applications in a simple and efficient way.

For more information, please refer to the [compiler](compilation/README.md) and [runtime](runtime/README.md) tutorials.

## Repository Structure

- [`compilation/`](compilation/README.md) - Tutorials for compiling models using the Mobilint qbcompiler
- [`runtime/`](runtime/README.md) - Tutorials for running compiled models using the Mobilint qbruntime
  - [`runtime/python/`](runtime/python/README.md) - Python runtime tutorials
  - [`runtime/cpp/`](runtime/cpp/README.md) - C++ cross-compiled runtime tutorials
- [`utilities/`](utilities/README.md) - Install and use Mobilint tools to inspect models and profile inference
- [`assets/`](assets/) - Images and diagrams used in the documentation

## Support & Issues

If you encounter any issues while following this tutorial, please contact our [technical support email](mailto:tech-support@mobilint.com).

# echo-memory-weaver

## Installation

Install [uv](https://docs.astral.sh/uv/getting-started/installation/), then create the environment. It uses Python 3.13 and includes the LangChain CLI.

```bash
uv sync
```

`hnswlib` is compiled during the install, so a C++ compiler is needed (`build-essential` on Debian and Ubuntu).

The app does not use PyTorch. For code that runs local models, add PyTorch and Transformers with one of these extras:

```bash
uv sync --extra cpu   # CPU build
uv sync --extra cuda  # CUDA 13.2 build, several GB larger
```

## Adding packages

```bash
# adding packages from 
# https://github.com/langchain-ai/langchain/tree/master/templates
uv run langchain app add $PROJECT_NAME

# adding custom GitHub repo packages
uv run langchain app add --repo $OWNER/$REPO
# or with whole git string (supports other git providers):
# uv run langchain app add git+https://github.com/hwchase17/chain-of-verification

# with a custom api mount point (defaults to `/{package_name}`)
uv run langchain app add $PROJECT_NAME --api_path=/my/custom/path/rag
```

The LangChain CLI registers packages only in Poetry projects. Answer no when it offers `pip install`, then add the package yourself:

```bash
uv add --editable ./packages/$PACKAGE_NAME
```

Note: you remove packages by their api path

```bash
uv run langchain app remove my/custom/path/rag
uv remove $PACKAGE_NAME
```

## Setup LangSmith (Optional)
LangSmith will help us trace, monitor and debug LangChain applications. 
You can sign up for LangSmith [here](https://smith.langchain.com/). 
If you don't have access, you can skip this section


```shell
export LANGCHAIN_TRACING_V2=true
export LANGCHAIN_API_KEY=<your-api-key>
export LANGCHAIN_PROJECT=<your-project>  # if not specified, defaults to "default"
```

## Launch LangServe

```bash
uv run langchain serve
```

## Running in Docker

This project folder includes a Dockerfile that allows you to easily build and host your LangServe app.

### Building the Image

To build the image, you simply:

```shell
docker build . -t my-langserve-app
```

If you tag your image with something other than `my-langserve-app`,
note it for use in the next step.

### Running the Image Locally

To run the image, you'll need to include any environment variables
necessary for your application.

In the below example, we inject the `OPENAI_API_KEY` environment
variable with the value set in my local environment
(`$OPENAI_API_KEY`)

We also expose port 8080 with the `-p 8080:8080` option.

```shell
docker run -e OPENAI_API_KEY=$OPENAI_API_KEY -p 8080:8080 my-langserve-app
```

FROM python:3.12-slim

WORKDIR /app

COPY . user_agent/
WORKDIR /app/user_agent

RUN if [ -f requirements.txt ]; then \
        pip install -r requirements.txt; \
    else \
        echo "No requirements.txt found"; \
    fi


RUN pip install uv

RUN uv pip install --system "nvidia-nat[all]"

COPY . /MyAgent

RUN pip install -e /MyAgent

EXPOSE 8088

CMD ["nat", "serve", "--config_file", "/MyAgent/my_nats_app/configs/config.yml", "--port", "8088", "--host", "0.0.0.0"]

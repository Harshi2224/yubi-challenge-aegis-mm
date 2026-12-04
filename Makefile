.PHONY: all run test build docker-build docker-run docker-export clean

all: run

run:
	cargo test --locked && cargo run --release --locked

test:
	cargo test --locked

build:
	cargo build --release --locked

docker-build:
	docker build -t aegis-mm .

docker-run: docker-build
	docker run --rm aegis-mm

docker-export: docker-build
	docker run --rm -v "$(CURDIR)/reports:/app/reports" aegis-mm

clean:
	cargo clean

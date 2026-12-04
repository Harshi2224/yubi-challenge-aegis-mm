FROM rust:1.85.0-slim-bookworm AS builder

WORKDIR /app
COPY Cargo.toml Cargo.lock ./
COPY src ./src
COPY tests ./tests

RUN cargo test --locked && cargo build --release --locked

FROM debian:bookworm-slim
WORKDIR /app
COPY --from=builder /app/target/release/aegis-mm /usr/local/bin/aegis-mm

RUN mkdir -p /app/reports
ENTRYPOINT ["/usr/local/bin/aegis-mm"]
CMD ["--scenario", "mix", "--steps", "3000", "--oos-seeds", "20", "--out-dir", "/app/reports"]

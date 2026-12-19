FROM golang:1.22 AS build
WORKDIR /src
COPY go.mod ./
COPY . .
RUN CGO_ENABLED=0 go build -trimpath -ldflags="-s -w" -o /out/envd ./cmd/envd

FROM gcr.io/distroless/static-debian12:nonroot
COPY --from=build /out/envd /envd
EXPOSE 7070
ENTRYPOINT ["/envd", "-addr", "0.0.0.0:7070"]

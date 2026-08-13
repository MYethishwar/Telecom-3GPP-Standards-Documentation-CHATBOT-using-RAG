# Static build served by nginx, with /api reverse-proxied to the backend
# service so the browser only ever talks to one origin.
FROM node:20-slim AS builder
WORKDIR /build
COPY package.json ./
RUN npm install
COPY . .
RUN npm run build

FROM nginx:1.27-alpine
COPY --from=builder /build/dist /usr/share/nginx/html
COPY nginx.conf /etc/nginx/conf.d/default.conf
EXPOSE 80

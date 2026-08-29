FROM nginx:1.27-alpine

COPY . /usr/share/nginx/html
COPY nginx.conf /etc/nginx/conf.d/default.conf
COPY docker-entrypoint.sh /docker-entrypoint.sh

RUN rm -f /usr/share/nginx/html/nginx.conf /usr/share/nginx/html/Dockerfile /usr/share/nginx/html/docker-entrypoint.sh \
    && chmod +x /docker-entrypoint.sh

EXPOSE 80

ENV API_URL=http://localhost:8000

ENTRYPOINT ["/docker-entrypoint.sh"]

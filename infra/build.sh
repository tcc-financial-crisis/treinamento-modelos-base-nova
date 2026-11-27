#!/usr/bin/env bash
# Builda a imagem, cria/publica no ECR e imprime o comando do terraform apply.
# Learner Lab (credenciais expiram a cada sessão):
#   export AWS_PROFILE=faculdade
set -euo pipefail
cd "$(dirname "$0")"

regiao="${AWS_DEFAULT_REGION:-us-east-1}"
conta=$(aws sts get-caller-identity --query Account --output text)
repo="crisis-tcc-treino"
imagem="${conta}.dkr.ecr.${regiao}.amazonaws.com/${repo}:latest"

aws ecr describe-repositories --repository-names "$repo" --region "$regiao" >/dev/null 2>&1 ||
  aws ecr create-repository --repository-name "$repo" --region "$regiao" >/dev/null

aws ecr get-login-password --region "$regiao" |
  docker login --username AWS --password-stdin "${conta}.dkr.ecr.${regiao}.amazonaws.com"

docker build --platform linux/amd64 -t "$imagem" ..
docker push "$imagem"

echo
echo "Imagem publicada: $imagem"
echo "Agora: terraform init && terraform apply -var=\"image_uri=$imagem\""

#!/usr/bin/env bash
# Builda a imagem, cria/publica no ECR e imprime o comando do terraform apply.
# Learner Lab (credenciais expiram a cada sessão):
#   export AWS_PROFILE=faculdade
set -euo pipefail
cd "$(dirname "$0")"

regiao="${AWS_DEFAULT_REGION:-us-east-1}"
conta=$(aws sts get-caller-identity --query Account --output text)
repo="crisis-tcc-treino"
# Tag imutável: com :latest fixo o Terraform não veria diff e a Lambda ficaria
# na imagem antiga depois de um rebuild.
tag=$(date -u +%Y%m%dT%H%M%SZ)
imagem="${conta}.dkr.ecr.${regiao}.amazonaws.com/${repo}:${tag}"

aws ecr describe-repositories --repository-names "$repo" --region "$regiao" >/dev/null 2>&1 ||
  aws ecr create-repository --repository-name "$repo" --region "$regiao" >/dev/null

aws ecr get-login-password --region "$regiao" |
  docker login --username AWS --password-stdin "${conta}.dkr.ecr.${regiao}.amazonaws.com"

# A imagem precisa do código do treino e do `model.py`/`publicacao.py` do serving:
# o payload do painel é montado aqui, no fim do treino. O contexto é montado
# achatado em build/ctx para o Dockerfile ficar com COPYs simples.
ctx="build/ctx"
rm -rf "$ctx"
mkdir -p "$ctx"
cp ../treinamento.py ../avaliacao.py ../baselines.py ../lambda_function.py \
   ../requirements-lambda.txt "$ctx"/
cp ../../crisis-prediction-poc/model.py ../../crisis-prediction-poc/publicacao.py "$ctx"/

# `--provenance=false --sbom=false --output type=docker` é obrigatório: sem isso
# o buildx publica um índice OCI com atestação (manifest list) e a Lambda recusa
# a imagem com "image manifest ... media type ... is not supported".
docker buildx build \
  --platform linux/amd64 \
  --provenance=false --sbom=false \
  --output type=docker \
  -f ../Dockerfile \
  -t "$imagem" "$ctx"
docker push "$imagem"

echo
echo "Imagem publicada: $imagem"
echo "Agora: terraform init && terraform apply -var=\"image_uri=$imagem\""

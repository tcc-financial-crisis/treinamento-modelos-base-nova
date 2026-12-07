# Lambda de treino em imagem de container: scikit-learn + scipy passam do limite
# de 250 MB descompactados do pacote/layer em zip.
FROM public.ecr.aws/lambda/python:3.12

COPY requirements-lambda.txt ${LAMBDA_TASK_ROOT}/
RUN pip install --no-cache-dir -r ${LAMBDA_TASK_ROOT}/requirements-lambda.txt

COPY treinamento.py avaliacao.py baselines.py lambda_function.py publicacao.py model.py ${LAMBDA_TASK_ROOT}/

CMD ["lambda_function.lambda_handler"]

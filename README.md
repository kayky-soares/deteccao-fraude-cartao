# Detecção de fraude em cartão de crédito

Notebook: [`deteccao_fraude.ipynb`](deteccao_fraude.ipynb)

## O problema
Encontrar transações fraudulentas numa base em que só cerca de 0,17% são fraude. Responder "não é fraude" para tudo daria mais de 99% de acurácia sem detectar nada. Por isso a avaliação olha para a classe de fraude:

- **Recall:** das fraudes reais, quantas foram encontradas.
- **Precisão:** das transações marcadas, quantas eram fraude.
- **F1:** equilíbrio entre as duas.
- **PR-AUC:** resume a curva de precisão e recall em todos os limiares.

## Dados
O notebook lê a base direto do [link público](https://storage.googleapis.com/download.tensorflow.org/data/creditcard.csv). O arquivo não fica no repositório.

## Preparação
- Remoção de linhas duplicadas.
- `Amount_log` com `np.log1p`.
- `Hora` (ciclo de 24 h desde o início da base) e `Segundos_desde_anterior`.
- Separação treino/teste (80/20) com `stratify`.
- `StandardScaler` dentro do `Pipeline`, ajustado só no treino.

## Comparação dos modelos (teste)
Métricas da classe de fraude. O teste tem 95 fraudes.

| Modelo | Limiar | Recall | Precisão | F1 | PR-AUC | Alarmes falsos |
|---|---|---|---|---|---|---|
| Logística balanced | 0,5 | 0,863 | 0,052 | 0,099 | 0,675 | 1482 |
| Logística balanced | 0,3 | 0,884 | 0,026 | 0,050 | 0,675 | 3192 |
| Random Forest balanced | 0,5 | 0,726 | 0,986 | 0,836 | 0,796 | 1 |
| Random Forest balanced | 0,3 | 0,758 | 0,935 | 0,837 | 0,796 | 5 |
| XGBoost ponderado | 0,5 | 0,789 | 0,872 | 0,829 | 0,815 | 11 |
| **XGBoost ponderado** | **0,3** | **0,800** | **0,800** | **0,800** | **0,815** | **19** |
| Logística undersampling | 0,5 | 0,874 | 0,049 | 0,093 | 0,579 | 1612 |
| Logística undersampling | 0,3 | 0,884 | 0,026 | 0,050 | 0,579 | 3153 |
| Logística SMOTE | 0,5 | 0,874 | 0,051 | 0,096 | 0,683 | 1560 |
| Logística SMOTE | 0,3 | 0,874 | 0,025 | 0,048 | 0,683 | 3274 |
| Random Forest ajustado | 0,5 | 0,811 | 0,524 | 0,636 | 0,743 | 70 |
| Random Forest ajustado | 0,3 | 0,821 | 0,162 | 0,270 | 0,743 | 404 |
| XGBoost ajustado | 0,5 | 0,853 | 0,168 | 0,280 | 0,716 | 402 |
| XGBoost ajustado | 0,3 | 0,863 | 0,075 | 0,138 | 0,716 | 1014 |

- Os maiores recalls vieram da regressão logística, mas com milhares de alarmes falsos.
- Undersampling e SMOTE tiveram recall parecido na logística, ambos com precisão muito baixa.
- O GridSearchCV pelo recall aumentou o recall de Random Forest e XGBoost, mas derrubou a precisão.

## Modelo e limiar escolhidos
**XGBoost ponderado com limiar 0,3**, escolhido por validação cruzada no treino: maior recall com precisão mínima de 50%.

No teste, baixar o limiar de 0,5 para 0,3 levou o recall de 0,789 para 0,800 (1 fraude a mais, de 75 para 76) e os alarmes falsos de 11 para 19. O ganho foi pequeno. O Random Forest balanced teve F1 e precisão maiores, mas encontrou menos fraudes.

## O que o SHAP mostrou
As variáveis que mais pesaram, pela média do valor absoluto do SHAP, foram V14 (2,30), V4 (1,33), V12 (1,09), V10 (0,90) e V11 (0,77).

- Valores baixos de V14, V12 e V10 tendem a empurrar a decisão para fraude. Em V4 e V11, são os valores altos.
- **Fraude detectada** (probabilidade próxima de 1): V14 (+5,94), V12 (+2,45) e V10 (+2,44) foram os maiores pesos.
- **Fraude não detectada** (probabilidade próxima de 0): V14 (-3,06), V12 (-2,49) e V3 (-1,82) puxaram para "normal". Os valores dessa transação não mostravam o padrão que o modelo associa a fraude.

Os valores nos gráficos estão padronizados e as contribuições do SHAP estão em log-odds. V1 a V28 são componentes de PCA, então não têm significado de negócio identificável.

## O que fiz além do roteiro
- Comparei peso de classe com undersampling e SMOTE (na regressão logística).
- Levei o Random Forest para o Pipeline, com ajuste de limiar e de hiperparâmetros.
- Escolhi modelo e limiar sem usar o conjunto de teste.
- Exigi uma precisão mínima na escolha, para não premiar recall com excesso de alarmes.
- Criei variáveis de tempo.
- Expliquei também uma fraude não detectada, se houver.

## Limitações
- A separação é aleatória. Em produção, o ideal é testar em transações posteriores às do treino.
- Sem identificador de cartão, não há histórico por cliente.
- Há poucas fraudes no teste, então pequenas diferenças entre modelos podem ser acaso.

## Como executar
Abra o notebook no Google Colab e use *Ambiente de execução → Executar tudo*.

## Observação: 
Projeto desenvolvido com apoio de IA (Claude) na escrita do código e da documentação. 

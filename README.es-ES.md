

![alt text](https://github.com/ziye2chen/LLMs-for-Mathematical-Analysis/blob/main/img/head.png)

# Modelos de Lenguaje Grande para el Análisis Matemático

La resolución de problemas matemáticos es un campo clave en la inteligencia artificial (IA) y un **benchmark** crítico para evaluar las capacidades de los modelos de lenguaje grande (LLM). Si bien se ha investigado extensamente los aspectos computacionales de las matemáticas, aún persiste una brecha significativa en el abordaje de tareas basadas en demostraciones, particularmente aquellas propias del análisis matemático. El razonamiento riguroso, las definiciones precisas y las demostraciones formales son componentes esenciales del análisis real; no obstante, estos aspectos han sido hasta ahora largamente ignorados en los conjuntos de datos y metodologías existentes.

Para cerrar esta brecha, presentamos el conjunto de datos **DEMI-MathAnalysis**, una colección de problemas orientados a demostraciones extraídos de temas como Sucesiones y Límites, Series Infinitas y Funciones Convexas. Junto con este conjunto de datos, se presenta un marco de trabajo guía diseñado para ayudar a los LLM a navegar las complejidades del razonamiento formal, asegurando que no solo generen respuestas, sino que también justifiquen sus pasos de manera lógica, consistente y matemáticamente sólida.

Al realizar un ajustefine-tuning (ajuste fino) a los LLM en DEMI-MathAnalysis y emplear nuestro marco de trabajo, hemos observado mejoras significativas en su capacidad para generar demostraciones lógicas, completas y elegantes. Este trabajo no solo destaca áreas críticas del razonamiento matemático previamente desatendidas por la investigación en IA, sino que también contribuye al desarrollo de modelos de IA más confiables, capaces de comprender y generar lenguaje matemático formalizado.

## Índice
- [Resumen](#overview)
- [Motivación](#motivation)
- [Conjunto de Datos](#dataset)
- [Marco de Trabajo y Modelo](#framework-and-model)
- [Ejecución de los Modelos](#to-run-the-models)
- [Referencias](#reference)

## Resumen

El proyecto DEMI-MathAnalysis proporciona:
1. Un **Conjunto de Datos**: Una colección curada de problemas de análisis real basados en demostraciones, extraídos de textos de autoridad.
2. Un **Marco de Trabajo**: Un flujo de trabajo para guiar a los LLM en la comprensión de problemas, la recuperación de teoremas y definiciones relevantes, y la generación de demostraciones lógicamente sólidas.

## Motivación

La mayoría de los conjuntos de datos matemáticos para LLM se centran en preguntas computacionales, dejando una brecha significativa en el entrenamiento para tareas de razonamiento formal. DEMI-MathAnalysis aborda esta brecha proporcionando desafíos orientados a demostraciones. Al hacerlo, ayudamos a los modelos a desarrollar el pensamiento preciso y estructurado requerido en las matemáticas avanzadas.

## Conjunto de Datos

**DEMI-MathAnalysis** cubre temas que suelen estudiarse en cursos universitarios de análisis real:
- Sucesiones y Límites
- Series Infinitas
- Funciones Continuas
- Diferenciación
- Integración e Integrales Impropias
- Series de Funciones
- Aproximación por Polinomios
- Funciones Convexas

El conjunto de datos se divide en:
- **Conjunto de Entrenamiento**: Usado para ajustarfine-tunar (ajustar) los modelos.
- **Conjunto de Benchmark**: Reservado para una evaluación imparcial.

Cada problema incluye una declaración detallada y metadatos. Los archivos de datos están disponibles [**aquí**](https://people.eecs.berkeley.edu/~hendrycks/MATH.tar).

## Marco de Trabajo y Modelo

Se ha construido un marco de trabajo especial para guiar a los LLM a través de un enfoque estructurado para resolver problemas matemáticos basados en demostraciones. Consiste en los siguientes pasos clave:

1. **Identificación del Problema**:  
   El LLM clasifica cada problema en una categoría específica (por ejemplo, Sucesiones y Límites, Series Infinitas, Funciones Convexas). Este paso asegura que las estrategias de razonamiento y el conocimiento recuperado se adapten a la naturaleza del problema.

2. **Construcción de Prompts**:  
   Una vez categorizado, el sistema construye un prompt integral. Esto incluye la declaración original del problema, la categoría identificada y el conocimiento relevante del dominio de una base de conocimientos curada (KB). Estos prompts estructurados proporcionan al modelo el contexto y las definiciones precisas necesarias para el razonamiento lógico.

3. **Integración de la Base de Conocimientos**:  
   La base de conocimientos (KB) contiene definiciones, teoremas y lemas esenciales del análisis real. Al recuperar dinámicamente la información más relevante, el marco de trabajo equipa al LLM con una base de principios matemáticos confiables, asegurando que las soluciones se apoyen en fundamentos formales correctos.

4. **Generación de la Solución**:  
   El LLM fine-tuned, ahora guiado por caminos de razonamiento explícitos y conocimiento preciso, produce una demostración paso a paso. Esto implica el uso de métodos como argumentos ε–δ, definiciones de límites y criterios de convergencia. El objetivo es garantizar que la solución no solo sea correcta, sino que también esté rigurosa y formalmente justificada.

<p align="center">
  <img src="https://github.com/ziye2chen/LLMs-for-Mathematical-Analysis/blob/main/img/framework.png" alt="head" width="600px" />
</p>

## Ejecución de los Modelos

Instale los paquetes requeridos:

```bash
pip install -r requirements.txt
```

Ejecute el código en [**RealAnalysis_Final_Code.ipynb**](https://github.com/ziye2chen/LLMs-for-Mathematical-Analysis/blob/main/RealAnalysis_Final_Code.ipynb)

Si desea cambiar el modelo, modifique **model_name** a continuación:

```python
if True:
    from unsloth import FastLanguageModel
    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name = "MathAnalysis_Qwen_Classifier", # YOUR MODEL YOU USED FOR TRAINING
        max_seq_length = 10240,
        dtype = dtype,
        load_in_4bit = load_in_4bit,
    )
    FastLanguageModel.for_inference(model) # Enable native 2x faster inference
```
```python
if True:
    from unsloth import FastLanguageModel
    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name = "MathAnalysis_Qwen_ProblemSolver", # YOUR MODEL YOU USED FOR TRAINING
        max_seq_length = 10240,
        dtype = dtype,
        load_in_4bit = load_in_4bit,
    )
    FastLanguageModel.for_inference(model) # Enable native 2x faster inference
```

- **"MathAnalysis_Qwen_Classifier"** y **"MathAnalysis_Qwen_Classifier"**: Qwen2.5-Math-7B-bnb-4bit fine-tuned
- **"MathAnalysis_Llama_Classifier"** y **"MathAnalysis_Llama_Classifier"**: Llama-3.2-3B-Instruct fine-tuned

Si desea elegir otro LLM y realizar un ajuste fino (fine-tuning), ejecute el código en [**pretraining.ipynb**](https://github.com/ziye2chen/LLMs-for-Mathematical-Analysis/blob/main/pretraining.ipynb).

## Referencias

```bibtex
@software{unsloth,
  author = {Daniel Han, Michael Han and Unsloth team},
  title = {Unsloth},
  url = {http://github.com/unslothai/unsloth},
  year = {2023}
}

@book{demidovich1964problems,
    title={Problems in Mathematical Analysis. Edited by B. Demidovich. Translated From the Russian by G. Yankovsky},
    author={Demidovich, B.P.},
    series={Russian Monographs and Texts on Advanced Mathematics and Physics},
    url={https://books.google.com/books?id=XdmpwgEACAAJ},
    year={1964},
    publisher = {Mir Publishers}  
}

@book{hata2007problems,
  title={Problems and Solutions in Real Analysis},
  author={Hata, M.},
  isbn={9789812776013},
  lccn={2008295629},
  series={Series on number theory and its applications},
  url={https://books.google.com/books?id=vSxkRgQe0AcC},
  year={2007},
  publisher={World Scientific}
}

@misc{dubey2024llama3herdmodels,
      title={The Llama 3 Herd of Models}, 
      author={Meta},
      year={2024},
      eprint={2407.21783},
      archivePrefix={arXiv},
      primaryClass={cs.AI},
      url={https://arxiv.org/abs/2407.21783}, 
}

@misc{yang2024qwen2technicalreport,
      title={Qwen2 Technical Report}, 
      author={Alibaba},
      year={2024},
      eprint={2407.10671},
      archivePrefix={arXiv},
      primaryClass={cs.CL},
      url={https://arxiv.org/abs/2407.10671}, 
}

@techreport{GPT4o,
    author = {OpenAI},
    title = {GPT-4o System Card},
    year = {2024}, 
    url = {https://cdn.openai.com/gpt-4o-system-card.pdf}
}

@techreport{OpenAIo1,
    author = {OpenAI},
    title = {OpenAI o1 System Card},
    year = {2024}, 
    url = {https://assets.ctfassets.net/kftzwdyauwt9/67qJD51Aur3eIc96iOfeOP/71551c3d223cd97e591aa89567306912/o1_system_card.pdf}
}
```

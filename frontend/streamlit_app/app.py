#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import streamlit as st
import sys
import os
import json
import pandas as pd
from pathlib import Path
from datetime import datetime  # ДОБАВЛЕНО

# Добавляем путь к модулям
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '../../backend/modules')))

from document_processor import DocumentProcessor
from embedding_service import EmbeddingService
from rag_pipeline import RAGPipeline
from rdf_populator import RDFPopulator
from shacl_validator import SHACLValidator
from document_generator import DocumentGenerator  # ДОБАВЛЕНО

# Настройка страницы
st.set_page_config(
    page_title="Интеллектуальная система управления стипендиями",
    page_icon="🎓",
    layout="wide"
)

# ---------- ИНИЦИАЛИЗАЦИЯ ----------
if 'processor' not in st.session_state:
    st.session_state.processor = DocumentProcessor()
if 'embedder' not in st.session_state:
    st.session_state.embedder = EmbeddingService()
if 'rag' not in st.session_state:
    # Единая инициализация RAG с указанием датасета
    st.session_state.rag = RAGPipeline(fuseki_dataset="ds")
if 'rdf' not in st.session_state:
    st.session_state.rdf = RDFPopulator(dataset="ds")
if 'validator' not in st.session_state:
    st.session_state.validator = SHACLValidator(dataset="ds")
if 'doc_gen' not in st.session_state:          # ДОБАВЛЕНО
    st.session_state.doc_gen = DocumentGenerator()

st.title("🎓 Интеллектуальная система управления стипендиями")
st.markdown("---")

# ---------- БОКОВАЯ ПАНЕЛЬ ----------
st.sidebar.title("Навигация")
page = st.sidebar.radio(
    "Выберите раздел:",
    ["📄 Загрузка документов",
     "🤖 Автонаполнение RDF",
     "💬 Чат-помощник",
     "📊 Дашборд",
     "🔍 SHACL-валидация"]
)

st.sidebar.markdown("---")
st.sidebar.subheader("📈 Статистика")

try:
    student_count = st.session_state.rdf.count_instances("Student")
    scholarship_count = st.session_state.rdf.count_instances("Scholarship")
    order_count = st.session_state.rdf.count_instances("Order")
    st.sidebar.metric("Студенты", student_count)
    st.sidebar.metric("Стипендии", scholarship_count)
    st.sidebar.metric("Приказы", order_count)
except:
    st.sidebar.warning("RDF хранилище недоступно")

# ============= СТРАНИЦА 1: ЗАГРУЗКА ДОКУМЕНТОВ =============
if page == "📄 Загрузка документов":
    st.header("📄 Загрузка документов в систему")
    col1, col2 = st.columns(2)
    with col1:
        st.subheader("Загрузить файл")
        uploaded_file = st.file_uploader(
            "Выберите PDF, DOCX или TXT файл",
            type=['pdf', 'docx', 'txt']
        )
        if uploaded_file:
            temp_path = f"/tmp/{uploaded_file.name}"
            with open(temp_path, "wb") as f:
                f.write(uploaded_file.getbuffer())
            with st.spinner("Обработка документа..."):
                chunks = st.session_state.processor.process_file(temp_path)
                st.session_state.embedder.add_chunks(chunks)
                st.success(f"✅ Документ обработан: {len(chunks)} чанков")
                with st.expander("Просмотр фрагментов"):
                    for i, chunk in enumerate(chunks[:3]):
                        st.text_area(
                            f"Фрагмент {i+1}",
                            chunk['text'][:300] + "...",
                            height=100,
                            key=f"chunk_{i}"
                        )
    with col2:
        st.subheader("Векторное хранилище")
        stats = st.session_state.embedder.get_collection_stats()
        st.metric("Всего чанков", stats['total_chunks'])
        st.subheader("Семантический поиск")
        search_query = st.text_input("Поиск по документам")
        if search_query:
            results = st.session_state.embedder.semantic_search(search_query, n_results=3)
            for res in results:
                with st.container():
                    st.write(f"**Сходство:** {res['similarity']:.2%}")
                    st.write(res['text'][:200] + "...")
                    st.caption(f"Источник: {res['metadata'].get('source', 'неизвестно')}")
                    st.divider()

# ============= СТРАНИЦА 2: АВТОНАПОЛНЕНИЕ RDF =============
elif page == "🤖 Автонаполнение RDF":
    st.header("🤖 Автоматическое наполнение RDF-хранилища")
    st.info("""
    **Алгоритм работы:**
    1. Поиск релевантных фрагментов в векторном хранилище
    2. Извлечение фактов с помощью LLM
    3. Генерация SPARQL INSERT запросов
    4. Выполнение запросов в Fuseki
    """)
    col1, col2 = st.columns(2)
    
    # ---------- СТИПЕНДИИ ----------
    with col1:
        st.subheader("Извлечение информации о стипендиях")
        if st.button("🚀 Извлечь стипендии из документов"):
            results = st.session_state.embedder.semantic_search("стипендия академическая социальная размер", n_results=10)
            all_facts = []
            for result in results:
                facts = st.session_state.rag.extract_scholarship_facts(result['text'])
                all_facts.extend(facts)
            unique_facts = {f['scholarship_name']: f for f in all_facts}.values()
            st.session_state.scholarship_facts = list(unique_facts)
            st.success(f"✅ Извлечено {len(unique_facts)} уникальных стипендий")
            st.dataframe(pd.DataFrame(st.session_state.scholarship_facts))
            query = st.session_state.rdf.create_sparql_insert_scholarships(st.session_state.scholarship_facts)
            with st.expander("Просмотр SPARQL запроса"):
                st.code(query, language="sparql")
            
            # Кнопка добавления стипендий
            if st.button("📤 Выполнить INSERT (стипендии)"):
                with st.spinner("Добавляю стипендии..."):
                    if not st.session_state.scholarship_facts:
                        st.error("❌ Нет данных о стипендиях для добавления.")
                    else:
                        st.write(f"**Количество стипендий:** {len(st.session_state.scholarship_facts)}")
                        st.write("**Пример первой стипендии:**")
                        st.json(st.session_state.scholarship_facts[0])
                        
                        query = st.session_state.rdf.create_sparql_insert_scholarships(st.session_state.scholarship_facts)
                        st.write("**Сгенерированный SPARQL запрос:**")
                        st.code(query, language="sparql")
                        
                        if st.session_state.rdf.execute_sparql_update(query):
                            st.balloons()
                            st.success("✅ Стипендии добавлены в RDF хранилище!")
                        else:
                            st.error("❌ Ошибка при добавлении стипендий. Смотри консоль.")
    
    # ---------- СТУДЕНТЫ ----------
    with col2:
        st.subheader("Извлечение информации о студентах")
        if st.button("🎓 Извлечь студентов из документов"):
            results = st.session_state.embedder.semantic_search("студент группа курс ФИО", n_results=10)
            all_facts = []
            for result in results:
                facts = st.session_state.rag.extract_student_facts(result['text'])
                all_facts.extend(facts)
            unique_facts = {f['full_name']: f for f in all_facts}.values()
            st.session_state.student_facts = list(unique_facts)
            st.success(f"✅ Извлечено {len(unique_facts)} уникальных студентов")
            st.dataframe(pd.DataFrame(st.session_state.student_facts))
            query = st.session_state.rdf.create_sparql_insert_students(st.session_state.student_facts)
            with st.expander("Просмотр SPARQL запроса"):
                st.code(query, language="sparql")
        
        # Кнопка добавления студентов
        if st.button("📤 Добавить студентов"):
            with st.spinner("Выполняю INSERT..."):
                if not st.session_state.student_facts:
                    st.error("❌ Нет данных о студентах для добавления.")
                else:
                    st.write(f"**Количество студентов:** {len(st.session_state.student_facts)}")
                    st.write("**Пример первого студента:**")
                    st.json(st.session_state.student_facts[0])
                    
                    query = st.session_state.rdf.create_sparql_insert_students(st.session_state.student_facts)
                    st.write("**Сгенерированный SPARQL запрос:**")
                    st.code(query, language="sparql")
                    
                    if st.session_state.rdf.execute_sparql_update(query):
                        st.balloons()
                        st.success("✅ Студенты добавлены в RDF хранилище!")
                    else:
                        st.error("❌ Ошибка при добавлении студентов. Смотри консоль.")

# ============= СТРАНИЦА 3: ЧАТ-ПОМОЩНИК (ИСПРАВЛЕНО, С ПРИКАЗАМИ) =============
elif page == "💬 Чат-помощник":
    st.header("💬 Чат-помощник по стипендиальной системе")

    # Инициализация истории чата
    if 'messages' not in st.session_state:
        st.session_state.messages = []

    # Инициализация состояния для подтверждения UPDATE
    if 'pending_update' not in st.session_state:
        st.session_state.pending_update = None  # хранит (sparql_query, prompt)

    # Отображаем историю чата
    for message in st.session_state.messages:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])

    # ---------- ОБРАБОТКА ПОДТВЕРЖДЕНИЯ UPDATE (ВНЕ ИСТОРИИ) ----------
    if st.session_state.pending_update:
        st.warning("⚠️ **Запрос на изменение данных**")
        sparql_query, original_prompt = st.session_state.pending_update
        
        with st.expander("📝 Сгенерированный SPARQL запрос", expanded=True):
            st.code(sparql_query, language="sparql")
        
        col1, col2 = st.columns(2)
        with col1:
            if st.button("✅ Подтвердить выполнение", key="confirm_update"):
                with st.spinner("Выполняю UPDATE..."):
                    success = st.session_state.rdf.execute_sparql_update(sparql_query)
                    if success:
                        response = "✅ Данные успешно обновлены."
                        st.session_state.messages.append({"role": "assistant", "content": response})
                        st.balloons()
                    else:
                        response = "❌ Ошибка при выполнении запроса. Смотри консоль."
                        st.session_state.messages.append({"role": "assistant", "content": response})
                # Сбрасываем состояние
                st.session_state.pending_update = None
                st.rerun()
        with col2:
            if st.button("❌ Отмена", key="cancel_update"):
                response = "⏸️ Операция отменена."
                st.session_state.messages.append({"role": "assistant", "content": response})
                st.session_state.pending_update = None
                st.rerun()

    # ---------- ПОЛЕ ВВОДА ЧАТА ----------
    if prompt := st.chat_input("Задайте вопрос о стипендиях, студентах или приказах..."):
        # Добавляем сообщение пользователя в историю
        st.session_state.messages.append({"role": "user", "content": prompt})
        with st.chat_message("user"):
            st.markdown(prompt)

        # Генерация ответа ассистента
        with st.chat_message("assistant"):
            with st.spinner("Думаю..."):
                
                # ---------- СПЕЦИАЛЬНАЯ ОБРАБОТКА: ФОРМИРОВАНИЕ ПРИКАЗА ----------
                if any(word in prompt.lower() for word in ['приказ', 'сформируй', 'сгенерируй', 'шаблон', 'приказа']):
                    scholarship_type = "академическая"
                    if "социальн" in prompt.lower():
                        scholarship_type = "социальная"
                    elif "повышен" in prompt.lower():
                        scholarship_type = "повышенная"
                    elif "именн" in prompt.lower():
                        scholarship_type = "именная"

                    if scholarship_type == "социальная":
                        query = """
                        PREFIX : <http://www.semanticweb.org/scholarship/ontology#>
                        SELECT ?student ?fullName ?groupName ?course ?hasSocialStatus
                        WHERE {
                            ?student a :Student .
                            ?student :fullName ?fullName .
                            ?student :groupName ?groupName .
                            OPTIONAL { ?student :course ?course . }
                            ?student :hasSocialStatus ?hasSocialStatus .
                            FILTER(?hasSocialStatus IN ("сирота", "инвалид", "малоимущий"))
                        }
                        """
                        amount = 3000.0
                    elif scholarship_type == "повышенная":
                        query = """
                        PREFIX : <http://www.semanticweb.org/scholarship/ontology#>
                        SELECT ?student ?fullName ?groupName ?course ?averageGrade
                        WHERE {
                            ?student a :Student .
                            ?student :fullName ?fullName .
                            ?student :groupName ?groupName .
                            OPTIONAL { ?student :course ?course . }
                            ?student :averageGrade ?averageGrade .
                            FILTER(?averageGrade >= 4.8)
                        }
                        """
                        amount = 4000.0
                    else:
                        query = """
                        PREFIX : <http://www.semanticweb.org/scholarship/ontology#>
                        SELECT ?student ?fullName ?groupName ?course ?averageGrade
                        WHERE {
                            ?student a :Student .
                            ?student :fullName ?fullName .
                            ?student :groupName ?groupName .
                            OPTIONAL { ?student :course ?course . }
                            OPTIONAL { ?student :averageGrade ?averageGrade . }
                        }
                        """
                        amount = 2000.0

                    results = st.session_state.rdf.execute_sparql_select(query)
                    if not results:
                        response = f"❌ Нет студентов, подходящих под критерии {scholarship_type} стипендии."
                    else:
                        students = []
                        for row in results:
                            student = {
                                'fullName': row['fullName']['value'],
                                'groupName': row['groupName']['value'],
                                'course': row.get('course', {}).get('value', ''),
                                'amount': amount
                            }
                            students.append(student)

                        doc_bytes = st.session_state.doc_gen.generate_order(
                            students=students,
                            scholarship_name=f"{scholarship_type.capitalize()} стипендия",
                            amount=amount
                        )

                        st.success(f"✅ Приказ сформирован. Найдено {len(students)} студентов.")
                        st.download_button(
                            label="📥 Скачать приказ (DOCX)",
                            data=doc_bytes,
                            file_name=f"prikaz_{scholarship_type}_{datetime.now().strftime('%Y%m%d')}.docx",
                            mime="application/vnd.openxmlformats-officedocument.wordprocessingml.document"
                        )
                        response = f"✅ Приказ на {scholarship_type} стипендию сформирован. Скачайте файл выше."

                    st.markdown(response)
                    st.session_state.messages.append({"role": "assistant", "content": response})
                    st.stop()  # Завершаем обработку, чтобы не выполнялся дальнейший код

                # ---------- ОБЫЧНАЯ ГЕНЕРАЦИЯ SPARQL (SELECT/UPDATE) ----------
                sparql_query = st.session_state.rag.natural_language_to_sparql(prompt)

                if not sparql_query:
                    response = "❌ Не удалось сгенерировать SPARQL-запрос."
                    st.markdown(response)
                    st.session_state.messages.append({"role": "assistant", "content": response})
                else:
                    with st.expander("📝 Сгенерированный SPARQL запрос"):
                        st.code(sparql_query, language="sparql")

                    # Определяем тип запроса
                    is_update = any(keyword in sparql_query.upper() 
                                    for keyword in ['DELETE', 'INSERT', 'CLEAR', 'DROP', 'LOAD', 'ADD', 'COPY', 'MOVE'])

                    if is_update:
                        # Это запрос на изменение — сохраняем в состояние для подтверждения
                        st.session_state.pending_update = (sparql_query, prompt)
                        response = "⏸️ Запрос на изменение данных. Подтвердите действие выше."
                        st.markdown(response)
                        st.session_state.messages.append({"role": "assistant", "content": response})
                        st.rerun()
                    else:
                        # SELECT-запрос — выполняем чтение
                        results = st.session_state.rdf.execute_sparql_select(sparql_query)

                        if not results:
                            response = "❌ Нет данных, соответствующих запросу."
                        else:
                            # Преобразование результатов
                            df_data = []
                            for row in results:
                                item = {var: val['value'] for var, val in row.items()}
                                df_data.append(item)

                            # Если запрос содержит ключевые слова для выгрузки — JSON
                            if any(word in prompt.lower() for word in ['json', 'выгрузи', 'список', 'все']):
                                st.json(df_data)
                                json_str = json.dumps(df_data, ensure_ascii=False, indent=2)
                                response = f"📋 **Результат запроса (JSON):**\n```json\n{json_str}\n```"
                            else:
                                # Обычный вопрос — текстовый ответ + таблица
                                response = st.session_state.rag.generate_answer(prompt, df_data)
                                with st.expander("📊 Исходные данные (таблица)"):
                                    st.dataframe(pd.DataFrame(df_data))

                        st.markdown(response)
                        st.session_state.messages.append({"role": "assistant", "content": response})

# ============= СТРАНИЦА 4: ДАШБОРД =============
elif page == "📊 Дашборд":
    st.header("📊 Аналитика стипендиального обеспечения")

    col1, col2, col3 = st.columns(3)
    with col1:
        st.metric("Всего студентов", "47", "↑12")
    with col2:
        st.metric("Стипендиатов", "38", "↑5")
    with col3:
        st.metric("Средний балл", "4.32", "↑0.15")

    import plotly.express as px

    df = pd.DataFrame({
        'Тип стипендии': ['Академическая', 'Социальная', 'Повышенная', 'Именная'],
        'Количество': [25, 8, 3, 2],
        'Сумма': [2000, 3000, 4000, 5000]
    })

    fig = px.bar(df, x='Тип стипендии', y='Количество', title='Распределение стипендий')
    st.plotly_chart(fig, width='stretch')

    fig2 = px.pie(df, values='Количество', names='Тип стипендии', title='Доли стипендий')
    st.plotly_chart(fig2, width='stretch')

# ============= СТРАНИЦА 5: SHACL-ВАЛИДАЦИЯ =============
elif page == "🔍 SHACL-валидация":
    st.header("🔍 SHACL-валидация RDF-графа")

    if st.button("Запустить валидацию"):
        with st.spinner("Выполняется проверка..."):
            report = st.session_state.validator.validate()
            if report['conforms']:
                st.success("✅ Граф соответствует всем SHACL-ограничениям!")
            else:
                st.error(f"❌ Найдено {len(report['errors'])} нарушений")
                for i, error in enumerate(report['errors']):
                    with st.expander(f"Ошибка {i+1}: {error['property']}"):
                        st.write(f"**Узел:** {error['node']}")
                        st.write(f"**Свойство:** {error['property']}")
                        st.write(f"**Сообщение:** {error['message']}")

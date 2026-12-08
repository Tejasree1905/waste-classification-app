# ---------------------------------------------------------
# IMAGE INPUT: UPLOAD OR CAMERA
# ---------------------------------------------------------

upload_col, preview_col = st.columns([1, 1.05], gap="large")

with upload_col:

    image_source = st.radio(
        "Choose how to provide the waste image",
        ["Upload image", "Use camera"],
        horizontal=True
    )

    if image_source == "Upload image":

        image_file = st.file_uploader(
            "Choose a waste image",
            type=["jpg", "jpeg", "png"],
            help="Upload a clear image of one waste item."
        )

    else:

        image_file = st.camera_input(
            "Take a photo of the waste item",
            help="Allow camera permission when prompted."
        )

    st.markdown(
        """
        <div class="small-note">
            Supported formats: JPG, JPEG and PNG<br>
            Tip: Use a well-lit image with one main item clearly visible.
        </div>
        """,
        unsafe_allow_html=True
    )


# ---------------------------------------------------------
# IMAGE PREVIEW
# ---------------------------------------------------------

image = None

with preview_col:

    if image_file is not None:

        image = Image.open(image_file).convert("RGB")

        st.image(
            image,
            caption="Image ready for analysis",
            use_container_width=True
        )

    else:

        st.info("Upload an image or take a photo to preview it.")


# ---------------------------------------------------------
# CLASSIFICATION BUTTON
# ---------------------------------------------------------

if image is not None:

    st.write("")

    classify_col, _ = st.columns([1, 2])

    with classify_col:

        classify_clicked = st.button(
            "♻️  Classify waste",
            use_container_width=True
        )

    if classify_clicked:

        try:

            with st.spinner("AI is analyzing your image..."):

                model = load_model()

                image_tensor = inference_transforms(
                    image
                ).unsqueeze(0)

                with torch.no_grad():

                    outputs = model(image_tensor)

                    probabilities = torch.softmax(
                        outputs[0], dim=0
                    )

                predicted_index = torch.argmax(
                    probabilities
                ).item()

                predicted_class = class_names[predicted_index]

                confidence = (
                    probabilities[predicted_index].item() * 100
                )

            st.write("")

            st.markdown(
                '<div class="section-title">Analysis result</div>',
                unsafe_allow_html=True
            )

            st.markdown(
                f"""
                <div class="result-card">
                    <div class="result-label">
                        Predicted waste category
                    </div>
                    <div class="result-name">
                        ♻️ {predicted_class}
                    </div>
                    <div class="small-note">
                        The model's highest-scoring category for this image.
                    </div>
                </div>
                """,
                unsafe_allow_html=True
            )

            metric_col1, metric_col2 = st.columns(2)

            with metric_col1:
                st.metric(
                    "Model confidence",
                    f"{confidence:.2f}%"
                )

            with metric_col2:
                st.metric(
                    "Categories checked",
                    len(class_names)
                )

            st.markdown(
                '<div class="section-title">Category probability breakdown</div>',
                unsafe_allow_html=True
            )

            results = {
                class_names[i].capitalize():
                float(probabilities[i].item())
                for i in range(len(class_names))
            }

            results_df = pd.DataFrame({
                "Category": list(results.keys()),
                "Probability": [
                    value * 100 for value in results.values()
                ]
            }).sort_values(
                "Probability",
                ascending=False
            )

            chart_col, table_col = st.columns([1.2, 1])

            with chart_col:

                st.bar_chart(
                    results_df.set_index("Category"),
                    y="Probability",
                    horizontal=True
                )

            with table_col:

                display_df = results_df.copy()

                display_df["Probability"] = (
                    display_df["Probability"].map(
                        lambda value: f"{value:.2f}%"
                    )
                )

                st.dataframe(
                    display_df,
                    hide_index=True,
                    use_container_width=True
                )

            st.caption(
                "Confidence is the model's predicted probability, "
                "not a guarantee that the classification is correct."
            )

        except Exception as error:

            st.error(
                f"Could not classify this image: {error}"
            )

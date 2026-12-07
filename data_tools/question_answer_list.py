"""Question templates of the category prompts; [class_name] is replaced by the class names joined with " | "."""

QUESTION_ALL = ["Segment the entire image and classify each category separately.",
                "Please perform segmentation on this image and highlight all identifiable elements.",
                "Perform segmentation on this image and label all detected categories.",
                "Please identify and segment all categories present in the image.",
                "Segment the image and label all categories detected.",
                "Could you segment the image and label each identifiable category?",
                "Segment the image to identify and label all visible categories.",
                "Segment and classify all elements in the image.",
                "Identify and segment all categories visible in the image.",
                "Can you segment and label the image?",
                "Might you segment this image?",
                "Can you perform segmentation on this image?",
                "Could you please segment this image?"
             ]

QUESTION_PARTIAL = ["Please segment only the [class_name] in the image.",
                    "Can you segment the [class_name] in the image?",
                    "Where is the [class_name] in this picture? Please respond with segmentation mask.",
                    "Where is '[class_name]' in this image? Please output segmentation mask.",
                    "Could you provide the segmentation mask for '[class_name]' in this image?",
                    "Please segment the image and highlight '[class_name]'."
                     ]

QUESTION_CONDITION = ["Please segment the image based on the category: [class_name].",
                      "Segment the image according to the specified category: [class_name].",
                      "Segment the image while focusing on the category: [class_name].",
                      "Please provide a segmentation map for the category: [class_name].",
                      "Segment the image with emphasis on the class: [class_name].",
                      "Please segment the image, focusing on the candidate category: [class_name].",
                      "Could you segment the image, considering the indicated class: [class_name]?"
                     ]

from docling.datamodel.layout_model_specs import LayoutModelType
from docling.datamodel.pipeline_options import LayoutOptions
from docling.models.base_layout_model import BaseLayoutModel
from docling.models.factories.base_factory import BaseFactory


class LayoutFactory(BaseFactory[BaseLayoutModel]):
    def __init__(self, *args, **kwargs):
        super().__init__("layout_engines", *args, **kwargs)

    def create_instance(self, options: LayoutOptions, **kwargs) -> BaseLayoutModel:
        if options.model_spec.name == LayoutModelType.DOCLING_LAYOUT_YOLO.value:
            from docling.models.stages.layout.layout_model import YoloLayoutModel
            return YoloLayoutModel(options=options, **kwargs)

        return super().create_instance(options=options, **kwargs)

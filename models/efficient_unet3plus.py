import torch
from torch import nn
from torchvision import models

class ConvWithActivation(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, activation=nn.SiLU(), upsample=None):
        super(ConvWithActivation, self).__init__()
        self.up = upsample
        if upsample is not None:
            self.upsample = nn.Upsample(scale_factor=upsample, mode='bilinear', align_corners=True)
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size, padding='same')
        self.activation = activation

    def forward(self, x):
        if self.up is not None:
            x = self.upsample(x)
        x = self.conv(x)
        x = self.activation(x)
        return x


# Load the pre-trained EfficientNet model
class ModifiedEfficientNet(nn.Module):
    def __init__(self, version=0, pretrained=True):
        super(ModifiedEfficientNet, self).__init__()
        if version == 0:
            model = models.efficientnet_b0(pretrained=pretrained)
        elif version == 1:
            model = models.efficientnet_b1(pretrained=pretrained)
        elif version == 2:
            model = models.efficientnet_b2(pretrained=pretrained)
        elif version == 3:
            model = models.efficientnet_b3(pretrained=pretrained)
        elif version == 4:
            model = models.efficientnet_b4(pretrained=pretrained)
        elif version == 5:
            model = models.efficientnet_b5(pretrained=pretrained)
        elif version == 6:
            model = models.efficientnet_b6(pretrained=pretrained)
        elif version == 7:
            model = models.efficientnet_b7(pretrained=pretrained)
        else:
            raise NotImplementedError('No this version')

        self.stage1 = model.features[0]
        # Use the features from the pre-trained model
        self.stage2t8 = model.features[1:8]
        # self.avgpool = model.avgpool
        # self.classifier = nn.Sequential()

    def forward(self, x):
        # Forward through the feature extractor
        feats = []
        x = self.stage1(x)
        for layers in self.stage2t8:
            x = layers(x)
            feats.append(x)

        return feats
'''
1,16,112,112 1
1, 24, 56, 56 2
1, 40, 28, 28 3
1, 80, 14, 14 4
1, 112, 14, 14 5
1, 192, 7, 7 6
1, 320, 7, 7 7
 // 1, 1280, 7, 7 7
'''
class UNet3Plus(nn.Module):
    def __init__(self, version=0, pretrained=True, n_cls=3):
        super(UNet3Plus, self).__init__()
        self.backbone = ModifiedEfficientNet(version=version, pretrained=pretrained)
        self.base_channel = self.backbone.stage2t8[0][0].out_channels
        self.each_layer_channel = []
        for i in range(1, 8):
            self.each_layer_channel.append(self.backbone.stage2t8[i - 1][0].out_channels)

        # Encoder
        self.max_pool_1t2 = nn.MaxPool2d(kernel_size=2, stride=2)
        self.max_pool_1t3 = nn.MaxPool2d(kernel_size=4, stride=4)
        self.max_pool_1t4 = nn.MaxPool2d(kernel_size=8, stride=8)
        self.max_pool_1t5 = nn.MaxPool2d(kernel_size=8, stride=8)
        self.max_pool_1t6 = nn.MaxPool2d(kernel_size=16, stride=16)

        self.max_pool_2t3 = nn.MaxPool2d(kernel_size=2, stride=2)
        self.max_pool_2t4 = nn.MaxPool2d(kernel_size=4, stride=4)
        self.max_pool_2t5 = nn.MaxPool2d(kernel_size=4, stride=4)
        self.max_pool_2t6 = nn.MaxPool2d(kernel_size=8, stride=8)

        self.max_pool_3t4 = nn.MaxPool2d(kernel_size=2, stride=2)
        self.max_pool_3t5 = nn.MaxPool2d(kernel_size=2, stride=2)
        self.max_pool_3t6 = nn.MaxPool2d(kernel_size=4, stride=4)

        self.max_pool_4t6 = nn.MaxPool2d(kernel_size=2, stride=2)

        self.max_pool_5t6 = nn.MaxPool2d(kernel_size=2, stride=2)

        self.conv1_1 = ConvWithActivation(self.each_layer_channel[0], self.base_channel, kernel_size=3)
        self.conv1_2 = ConvWithActivation(self.each_layer_channel[0], self.base_channel, kernel_size=3)
        self.conv1_3 = ConvWithActivation(self.each_layer_channel[0], self.base_channel, kernel_size=3)
        self.conv1_4 = ConvWithActivation(self.each_layer_channel[0], self.base_channel, kernel_size=3)
        self.conv1_5 = ConvWithActivation(self.each_layer_channel[0], self.base_channel, kernel_size=3)
        self.conv1_6 = ConvWithActivation(self.each_layer_channel[0], self.base_channel, kernel_size=3)

        self.conv2_2 = ConvWithActivation(self.each_layer_channel[1], self.base_channel, kernel_size=3)
        self.conv2_3 = ConvWithActivation(self.each_layer_channel[1], self.base_channel, kernel_size=3)
        self.conv2_4 = ConvWithActivation(self.each_layer_channel[1], self.base_channel, kernel_size=3)
        self.conv2_5 = ConvWithActivation(self.each_layer_channel[1], self.base_channel, kernel_size=3)
        self.conv2_6 = ConvWithActivation(self.each_layer_channel[1], self.base_channel, kernel_size=3)

        self.conv3_3 = ConvWithActivation(self.each_layer_channel[2], self.base_channel, kernel_size=3)
        self.conv3_4 = ConvWithActivation(self.each_layer_channel[2], self.base_channel, kernel_size=3)
        self.conv3_5 = ConvWithActivation(self.each_layer_channel[2], self.base_channel, kernel_size=3)
        self.conv3_6 = ConvWithActivation(self.each_layer_channel[2], self.base_channel, kernel_size=3)

        self.conv4_4 = ConvWithActivation(self.each_layer_channel[3], self.base_channel, kernel_size=3)
        self.conv4_5 = ConvWithActivation(self.each_layer_channel[3], self.base_channel, kernel_size=3)
        self.conv4_6 = ConvWithActivation(self.each_layer_channel[3], self.base_channel, kernel_size=3)

        self.conv5_5 = ConvWithActivation(self.each_layer_channel[4], self.base_channel, kernel_size=3)
        self.conv5_6 = ConvWithActivation(self.each_layer_channel[4], self.base_channel, kernel_size=3)

        self.conv6_6 = ConvWithActivation(self.each_layer_channel[5], self.base_channel, kernel_size=3)


        # Decoder
        self.conv7_6 = ConvWithActivation(self.each_layer_channel[6], self.base_channel, kernel_size=3)
        self.conv7_5 = ConvWithActivation(self.each_layer_channel[6], self.base_channel, kernel_size=3, upsample=2)
        self.conv7_4 = ConvWithActivation(self.each_layer_channel[6], self.base_channel, kernel_size=3,
                                              upsample=2)
        self.conv7_3 = ConvWithActivation(self.each_layer_channel[6], self.base_channel, kernel_size=3,
                                              upsample=4)
        self.conv7_2 = ConvWithActivation(self.each_layer_channel[6], self.base_channel, kernel_size=3,
                                              upsample=8)
        self.conv7_1 = ConvWithActivation(self.each_layer_channel[6], self.base_channel, kernel_size=3,
                                              upsample=16)

        self.conv6_5 = ConvWithActivation(self.base_channel * 7, self.base_channel, kernel_size=3,
                                              upsample=2)
        self.conv6_4 = ConvWithActivation(self.base_channel * 7, self.base_channel, kernel_size=3,
                                              upsample=2)
        self.conv6_3 = ConvWithActivation(self.base_channel * 7, self.base_channel, kernel_size=3,
                                              upsample=4)
        self.conv6_2 = ConvWithActivation(self.base_channel * 7, self.base_channel, kernel_size=3,
                                              upsample=8)
        self.conv6_1 = ConvWithActivation(self.base_channel * 7, self.base_channel, kernel_size=3,
                                              upsample=16)

        self.conv5_4 = ConvWithActivation(self.base_channel * 7, self.base_channel, kernel_size=3)
        self.conv5_3 = ConvWithActivation(self.base_channel * 7, self.base_channel, kernel_size=3,
                                              upsample=2)
        self.conv5_2 = ConvWithActivation(self.base_channel * 7, self.base_channel, kernel_size=3,
                                              upsample=4)
        self.conv5_1 = ConvWithActivation(self.base_channel * 7, self.base_channel, kernel_size=3,
                                              upsample=8)

        self.conv4_3 = ConvWithActivation(self.base_channel * 7, self.base_channel, kernel_size=3,
                                          upsample=2)
        self.conv4_2 = ConvWithActivation(self.base_channel * 7, self.base_channel, kernel_size=3,
                                          upsample=4)
        self.conv4_1 = ConvWithActivation(self.base_channel * 7, self.base_channel, kernel_size=3,
                                          upsample=8)

        self.conv3_2 = ConvWithActivation(self.base_channel * 7, self.base_channel, kernel_size=3,
                                          upsample=2)
        self.conv3_1 = ConvWithActivation(self.base_channel * 7, self.base_channel, kernel_size=3,
                                          upsample=4)

        self.conv2_1 = ConvWithActivation(self.base_channel * 7, self.base_channel, kernel_size=3,
                                          upsample=2)


        self.head1 = ConvWithActivation(self.base_channel * 7, n_cls, kernel_size=3,
                                          upsample=2)


    def VSS(self, feats):
        return feats

    def forward(self, x):
        feats = self.backbone(x)

        e1 = feats[0]
        e2 = feats[1]
        e3 = feats[2]
        e4 = feats[3]
        e5 = feats[4]
        e6 = feats[5]
        e7 = feats[6]

        e1_1 = self.conv1_1(e1)
        e1_2 = self.max_pool_1t2(e1)
        e1_2 = self.conv1_2(e1_2)
        e1_3 = self.max_pool_1t3(e1)
        e1_3 = self.conv1_3(e1_3)
        e1_4 = self.max_pool_1t4(e1)
        e1_4 = self.conv1_4(e1_4)
        e1_5 = self.max_pool_1t5(e1)
        e1_5 = self.conv1_5(e1_5)
        e1_6 = self.max_pool_1t6(e1)
        e1_6 = self.conv1_6(e1_6)

        e2_2 = self.conv2_2(e2)
        e2_3 = self.max_pool_2t3(e2)
        e2_3 = self.conv2_3(e2_3)
        e2_4 = self.max_pool_2t4(e2)
        e2_4 = self.conv2_4(e2_4)
        e2_5 = self.max_pool_2t5(e2)
        e2_5 = self.conv2_5(e2_5)
        e2_6 = self.max_pool_2t6(e2)
        e2_6 = self.conv2_6(e2_6)

        e3_3 = self.conv3_3(e3)
        e3_4 = self.max_pool_3t4(e3)
        e3_4 = self.conv3_4(e3_4)
        e3_5 = self.max_pool_3t5(e3)
        e3_5 = self.conv3_5(e3_5)
        e3_6 = self.max_pool_3t6(e3)
        e3_6 = self.conv3_6(e3_6)

        e4_4 = self.conv4_4(e4)
        e4_5 = self.conv4_5(e4)
        e4_6 = self.max_pool_4t6(e4)
        e4_6 = self.conv4_6(e4_6)

        e5_5 = self.conv5_5(e5)
        e5_6 = self.max_pool_5t6(e5)
        e5_6 = self.conv5_6(e5_6)

        e6_6 = self.conv6_6(e6)


        # decoder
        d7 = e7
        d7_6 = self.conv7_6(d7)
        d7_5 = self.conv7_5(d7)
        d7_4 = self.conv7_4(d7)
        d7_3 = self.conv7_3(d7)
        d7_2 = self.conv7_2(d7)
        d7_1 = self.conv7_1(d7)

        d6 = torch.cat((e1_6, e2_6, e3_6, e4_6, e5_6, e6_6, d7_6), dim=1)
        d6_5 = self.conv6_5(d6)
        d6_4 = self.conv6_4(d6)
        d6_3 = self.conv6_3(d6)
        d6_2 = self.conv6_2(d6)
        d6_1 = self.conv6_1(d6)

        d5 = torch.cat((e1_5, e2_5, e3_5, e4_5, e5_5, d6_5, d7_5), dim=1)
        d5_4 = self.conv5_4(d5)
        d5_3 = self.conv5_3(d5)
        d5_2 = self.conv5_2(d5)
        d5_1 = self.conv5_1(d5)

        d4 = torch.cat((e1_4, e2_4, e3_4, e4_4, d5_4, d6_4, d7_4), dim=1)
        d4_3 = self.conv4_3(d4)
        d4_2 = self.conv4_2(d4)
        d4_1 = self.conv4_1(d4)

        d3 = torch.cat((e1_3, e2_3, e3_3, d4_3, d5_3, d6_3, d7_3), dim=1)
        d3_2 = self.conv3_2(d3)
        d3_1 = self.conv3_1(d3)

        d2 = torch.cat((e1_2, e2_2, d3_2, d4_2, d5_2, d6_2, d7_2), dim=1)
        d2_1 = self.conv2_1(d2)

        d1 = torch.cat((e1_1, d2_1, d3_1, d4_1, d5_1, d6_1, d7_1), dim=1)

        out = self.head1(d1)

        return out


# model = UNet3Plus(version=0)
# # input_tensor = torch.randn(1, 3, 640, 640)
# # final = model(input_tensor)
# # print(final.shape)
# from torchsummary import summary
# summary(model, input_size=(3, 640, 640))

#
# # Instantiate the modified model
# modified_model = ModifiedEfficientNet()
#
# # Example input
# input_tensor = torch.randn(1, 3, 224, 224)
#
# # Get both final and intermediate outputs
# final_output = modified_model(input_tensor)
#
# print("Final output shape:", final_output)
// QuPath Groovy script to export annotations
// This script can be run in QuPath to export annotations in GeoJSON format

import qupath.lib.gui.scripting.QPEx
import qupath.lib.io.GsonTools
import qupath.lib.objects.PathObject
import groovy.json.JsonBuilder

// Get current image
def imageData = QPEx.getCurrentImageData()
if (imageData == null) {
    print "No image open!"
    return
}

// Get annotations
def annotations = imageData.getHierarchy().getAnnotationObjects()

// Export path
def exportPath = QPEx.buildFilePath(QPEx.PROJECT_BASE_DIR, "annotations", imageData.getServer().getDisplayedImageName() + ".geojson")

// Create directory if needed
def exportDir = new File(exportPath).getParentFile()
if (!exportDir.exists()) {
    exportDir.mkdirs()
}

// Export annotations
def gson = GsonTools.getInstance(true)
def json = gson.toJson(annotations)

// Write to file
new File(exportPath).write(json)

print "Annotations exported to: " + exportPath

